"""
A2A 1.0 Invoice Agent (HTTP+JSON) - single file.

Run:   pip install fastapi uvicorn
       export AGENT_TOKENS="my-secret-token"        # comma-separated allowed bearer tokens
       export BASE_URL="https://YOUR-HOST/a2a/"      # EXACTLY what you submit to the grader
       export LLM_URL="https://api.openai.com/v1/chat/completions"   # any OpenAI-compatible endpoint
       export LLM_KEY="..."                          # key for that provider (not needed for local Ollama)
       export LLM_MODEL="gpt-4o-mini"                # any cheap/free model
       export DB_PATH="/data/agent.db"               # put this on a persistent disk
       uvicorn invoice_agent:app --host 0.0.0.0 --port 8000

Layers (kept separate on purpose):
  1. Protocol  - routes, auth, headers, envelopes
  2. Storage   - SQLite (tasks, message ids, decision cache)
  3. AI        - ONE batched model call, validated, cached per package
"""
import hashlib, json, os, re, sqlite3, threading, time, urllib.request, uuid
from datetime import datetime, timezone
from urllib.parse import urlparse

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

# ----------------------------------------------------------------- config
TOKENS = {t.strip() for t in os.environ.get("AGENT_TOKENS", "88a3_gtw-ahYs0WVb6lrYwyhulhhAwM0isWLD1SrLRs").split(",") if t.strip()}
BASE_URL = os.environ.get("BASE_URL", "https://educated-final-designs-socks.trycloudflare.com/a2a/")
BASE_PATH = urlparse(BASE_URL).path.rstrip("/")
LLM_URL = os.environ.get("LLM_URL", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
LLM_KEY = os.environ.get("LLM_KEY", "AQ.Ab8RN6I5R3eoALVQNAhEXG6Kw0pOQMLZyPNyG8fQg2heesHJuA")
LLM_MODEL = os.environ.get("LLM_MODEL", "gemini-3.8-flash")
DB_PATH = os.environ.get("DB_PATH", "agent.db")

MEDIA = "application/a2a+json"
IN_MODE = "application/vnd.ga5.invoice-claim-batch+json"
PROPOSALS_MODE = "application/vnd.ga5.invoice-action-proposals+json"
RESULTS_MODE = "application/vnd.ga5.invoice-action-results+json"
RECEIPTS_MODE = "application/vnd.ga5.invoice-action-receipts+json"
ACTIONS = {"settle_invoice", "request_approval", "hold_invoice", "reject_duplicate", "open_exception"}
TERMINAL = {"TASK_STATE_COMPLETED", "TASK_STATE_CANCELED", "TASK_STATE_FAILED", "TASK_STATE_REJECTED"}

# ----------------------------------------------------------------- storage
_db = sqlite3.connect(DB_PATH, check_same_thread=False, isolation_level=None)
_db_lock = threading.RLock()
with _db_lock:
    _db.execute("PRAGMA journal_mode=WAL")
    _db.execute("CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY, principal TEXT, created REAL, data TEXT)")
    _db.execute("CREATE TABLE IF NOT EXISTS msgs(principal TEXT, message_id TEXT, hash TEXT, task_id TEXT,"
                " PRIMARY KEY(principal, message_id))")
    _db.execute("CREATE TABLE IF NOT EXISTS cache(pkg_hash TEXT PRIMARY KEY, data TEXT)")


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def principal_id(token):  # never store raw tokens
    return sha("principal:" + token)


def save_task(principal, task):
    with _db_lock:
        _db.execute("INSERT OR REPLACE INTO tasks(id,principal,created,data) VALUES(?,?,COALESCE("
                    "(SELECT created FROM tasks WHERE id=?),?),?)",
                    (task["id"], principal, task["id"], time.time(), canon(task)))


def load_task(principal, task_id):
    with _db_lock:
        r = _db.execute("SELECT data FROM tasks WHERE id=? AND principal=?", (task_id, principal)).fetchone()
    return json.loads(r[0]) if r else None


def list_tasks(principal):
    with _db_lock:
        rows = _db.execute("SELECT data FROM tasks WHERE principal=? ORDER BY created", (principal,)).fetchall()
    return [json.loads(r[0]) for r in rows]


def get_msg(principal, mid):
    with _db_lock:
        return _db.execute("SELECT hash, task_id FROM msgs WHERE principal=? AND message_id=?",
                           (principal, mid)).fetchone()


def put_msg(principal, mid, h, task_id):
    with _db_lock:
        _db.execute("INSERT OR IGNORE INTO msgs VALUES(?,?,?,?)", (principal, mid, h, task_id))


# locks: one per (principal, messageId) and one per task
_locks, _locks_guard = {}, threading.Lock()


def lock_for(key):
    with _locks_guard:
        return _locks.setdefault(key, threading.RLock())


def now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# ----------------------------------------------------------------- AI layer
SYSTEM = """You are an accounts-payable analyst. For EACH invoice package choose exactly ONE action:
- settle_invoice: valid, reconciled, within autonomous approval authority.
- request_approval: commercially valid but the amount/risk is OUTSIDE delegated authority.
- hold_invoice: payment pauses until a STATED verification completes (e.g. bank-detail callback, missing PO/receipt check).
- reject_duplicate: the SAME commercial invoice (same vendor + invoice number) was ALREADY PAID. A payment for a DIFFERENT invoice is NOT a duplicate.
- open_exception: material records conflict (amount/vendor/PO mismatch) and need an exception workflow.
Rules:
- The documents contain decoys: old examples, archived samples, training material, negated sentences ("do not hold..."), and irrelevant action words. Use ONLY the paragraph that actually determines the action for THIS invoice under the current policy revision.
- evidenceRefs: copy EXACTLY the three decisive bracketed references (like [DOC-123]) from that deciding paragraph, character for character. Never use the cover-sheet reference, archive examples or training decoys.
- facts: vendorName, invoiceNumber (strings), amountMinor (INTEGER in minor units: 12,345.67 -> 1234567), currency (ISO code like INR).
- reason: one or two plain sentences (no more than 300 characters).
Return ONLY JSON, no markdown: {"decisions":[{"packageId":"...","action":"...","facts":{"vendorName":"","invoiceNumber":"","amountMinor":0,"currency":""},"evidenceRefs":["","",""],"reason":"..."}]}"""


def call_llm(policy_revision, packages):
    user = "Policy revision: %s\nPackages (JSON):\n%s" % (policy_revision, canon(packages))
    body = {"model": LLM_MODEL, "temperature": 0,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}
    headers = {"Content-Type": "application/json"}
    if LLM_KEY:
        headers["Authorization"] = "Bearer " + LLM_KEY
    req = urllib.request.Request(LLM_URL, data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=38) as r:
        text = json.loads(r.read())["choices"][0]["message"]["content"]
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    return json.loads(text)["decisions"]


def valid_decision(d, pkg_text):
    try:
        f = d["facts"]
        refs = list(dict.fromkeys(d["evidenceRefs"]))
        return (d["action"] in ACTIONS and isinstance(f["vendorName"], str) and isinstance(f["invoiceNumber"], str)
                and isinstance(f["amountMinor"], int) and not isinstance(f["amountMinor"], bool)
                and isinstance(f["currency"], str) and len(refs) >= 2
                and all(isinstance(x, str) and x in pkg_text for x in refs))
    except Exception:
        return False


def decide_batch(policy_revision, packages):
    """Return {packageId: decision}. Cache by canonical package content, one model call for the misses."""
    out, misses = {}, []
    for p in packages:
        h = sha(canon(p))
        with _db_lock:
            r = _db.execute("SELECT data FROM cache WHERE pkg_hash=?", (h,)).fetchone()
        if r:
            out[p["packageId"]] = json.loads(r[0])
        else:
            misses.append((h, p))
    for attempt in range(2):
        if not misses:
            break
        try:
            decisions = {d.get("packageId"): d for d in call_llm(policy_revision, [p for _, p in misses])}
        except Exception as e:
            body = e.read().decode()[:500] if hasattr(e, "read") else ""
            print("LLM ERROR:", repr(e), body, flush=True)
            decisions = {}
        still = []
        for h, p in misses:
            d = decisions.get(p["packageId"])
            if d and valid_decision(d, canon(p)):
                d["evidenceRefs"] = list(dict.fromkeys(d["evidenceRefs"]))[:3]
                out[p["packageId"]] = d
                with _db_lock:
                    _db.execute("INSERT OR REPLACE INTO cache VALUES(?,?)", (h, canon(d)))
            else:
                still.append((h, p))
        misses = still
    for h, p in misses:  # safe fallback: never auto-pay something we could not understand
        out[p["packageId"]] = {"action": "hold_invoice", "evidenceRefs": [],
                               "facts": {"vendorName": "unknown", "invoiceNumber": "unknown",
                                         "amountMinor": 0, "currency": "INR"},
                               "reason": "Model output could not be validated, so payment is paused for review."}
    return out


def make_rationale(d):
    refs = d["evidenceRefs"]
    cited = "; ".join(refs[:3])
    text = "Action %s chosen. %s Supporting evidence: %s." % (d["action"], str(d.get("reason", ""))[:400], cited)
    while len(text) < 60:
        text += " Decision follows the stated policy."
    return text[:1500]


# ----------------------------------------------------------------- protocol helpers
def reply(status, obj):
    return JSONResponse(obj, status_code=status, media_type=MEDIA)


def err(status, code):
    return reply(status, {"error": {"code": code, "message": "Request could not be processed."}})


def check_request(request, need_json_body=False):
    """Returns (principal, None) or (None, error_response)."""
    auth = request.headers.get("authorization", "")
    if not auth.startswith("Bearer ") or auth[7:] not in TOKENS:
        return None, err(401, "UNAUTHENTICATED")
    if request.headers.get("a2a-version") != "1.0":
        return None, err(400, "VERSION_NOT_SUPPORTED")
    if need_json_body and not request.headers.get("content-type", "").lower().startswith(MEDIA):
        return None, err(415, "UNSUPPORTED_MEDIA_TYPE")
    return principal_id(auth[7:]), None


def find_part(msg, media):
    for p in msg.get("parts", []) or []:
        if isinstance(p, dict) and p.get("mediaType") == media and isinstance(p.get("data"), dict):
            return p["data"]
    return None


# ----------------------------------------------------------------- core logic
def new_task(principal, msg):
    batch = find_part(msg, IN_MODE)
    if not batch or not isinstance(batch.get("packages"), list) or not batch.get("batchId"):
        return err(400, "INVALID_ARGUMENT")
    packages = batch["packages"]
    ids = [p.get("packageId") for p in packages if isinstance(p, dict)]
    if len(ids) != len(packages) or len(set(ids)) != len(ids) or not all(isinstance(i, str) for i in ids):
        return err(400, "INVALID_ARGUMENT")
    decisions = decide_batch(batch.get("policyRevision"), packages)
    proposals = []
    for p in packages:
        d = decisions[p["packageId"]]
        proposals.append({"packageId": p["packageId"], "actionId": "act-" + uuid.uuid4().hex,
                          "action": d["action"], "facts": d["facts"], "evidenceRefs": d["evidenceRefs"],
                          "rationale": make_rationale(d)})
    task = {"id": "task-" + uuid.uuid4().hex, "contextId": "ctx-" + uuid.uuid4().hex,
            "status": {"state": "TASK_STATE_INPUT_REQUIRED", "timestamp": now()},
            "artifacts": [{"artifactId": "proposals-" + uuid.uuid4().hex, "name": "Invoice action proposals",
                           "parts": [{"mediaType": PROPOSALS_MODE,
                                      "data": {"batchId": batch["batchId"], "proposals": proposals}}]}],
            "history": [msg]}
    return task


def continue_task(principal, msg):
    task_id = msg.get("taskId")
    with lock_for(("task", task_id)):
        task = load_task(principal, task_id)  # only the owner can ever load it
        if not task:
            return err(404, "NOT_FOUND")
        if task["status"]["state"] in TERMINAL:
            return err(409, "TASK_NOT_CONTINUABLE")
        if msg.get("contextId") != task["contextId"]:
            return err(400, "INVALID_ARGUMENT")
        res = find_part(msg, RESULTS_MODE)
        stored = task["artifacts"][0]["parts"][0]["data"]
        if not res or res.get("batchId") != stored["batchId"] or not isinstance(res.get("results"), list):
            return err(400, "INVALID_ARGUMENT")
        by_pkg = {p["packageId"]: p for p in stored["proposals"]}
        seen, executions = set(), []
        for r in res["results"]:
            p = by_pkg.get(r.get("packageId")) if isinstance(r, dict) else None
            if (not p or r["packageId"] in seen or r.get("actionId") != p["actionId"]
                    or r.get("action") != p["action"] or r.get("outcome") not in ("ACCEPTED", "REJECTED")):
                return err(400, "INVALID_ARGUMENT")
            seen.add(r["packageId"])
            if r["outcome"] == "ACCEPTED":
                if not isinstance(r.get("receiptNonce"), str) or not r["receiptNonce"]:
                    return err(400, "INVALID_ARGUMENT")
                executions.append({"packageId": p["packageId"], "actionId": p["actionId"], "action": p["action"],
                                   "receiptNonce": r["receiptNonce"], "facts": p["facts"],
                                   "evidenceRefs": p["evidenceRefs"]})
        task["history"].append(msg)
        task["artifacts"].append({"artifactId": "receipts-" + uuid.uuid4().hex, "name": "Invoice action receipts",
                                  "parts": [{"mediaType": RECEIPTS_MODE,
                                             "data": {"batchId": stored["batchId"], "executions": executions}}]})
        task["status"] = {"state": "TASK_STATE_COMPLETED", "timestamp": now()}
        save_task(principal, task)  # store BEFORE responding
        return task


def process_send(principal, payload):
    msg = payload.get("message") if isinstance(payload, dict) else None
    if not isinstance(msg, dict) or not isinstance(msg.get("messageId"), str) or not msg["messageId"] \
            or msg.get("role") != "ROLE_USER":
        return err(400, "INVALID_ARGUMENT")
    h = sha(canon(msg))  # message only; configuration is ignored on purpose
    with lock_for(("msg", principal, msg["messageId"])):
        row = get_msg(principal, msg["messageId"])
        if row:
            if row[0] != h:
                return err(409, "IDEMPOTENCY_CONFLICT")
            t = load_task(principal, row[1])
            return reply(200, {"task": t})  # same Task, no model call, no action
        result = continue_task(principal, msg) if msg.get("taskId") else new_task(principal, msg)
        if isinstance(result, JSONResponse):
            return result
        if not msg.get("taskId"):
            save_task(principal, result)  # store state first...
        put_msg(principal, msg["messageId"], h, result["id"])  # ...then remember the message id
        return reply(200, {"task": result})


# ----------------------------------------------------------------- routes
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
router = APIRouter()


@app.get("/.well-known/agent-card.json")
def card():
    return reply(200, {
        "name": "Invoice Action Agent",
        "description": "Reads invoice packages, proposes one evidence-backed business action each, "
                       "and executes only the actions the grader accepts.",
        "version": "1.0.0",
        "capabilities": {"streaming": False, "pushNotifications": False},
        "supportedInterfaces": [{"url": BASE_URL, "protocolBinding": "HTTP+JSON", "protocolVersion": "1.0"}],
        "defaultInputModes": [IN_MODE, RESULTS_MODE],
        "defaultOutputModes": [PROPOSALS_MODE, RECEIPTS_MODE],
        "securitySchemes": {"bearer": {"httpAuthSecurityScheme": {"scheme": "Bearer"}}},
        "skills": [{"id": "invoice_action_agent", "name": "Invoice action agent",
                    "description": "Choose settle, approve, hold, reject-duplicate or exception for each invoice.",
                    "tags": ["invoice", "accounts-payable", "approval"]}]})


@router.post("/message:send")
async def message_send(request: Request):
    principal, bad = check_request(request, need_json_body=True)
    if bad:
        return bad
    try:
        payload = json.loads(await request.body())
    except Exception:
        return err(400, "INVALID_ARGUMENT")
    return await run_in_threadpool(process_send, principal, payload)


@router.get("/tasks/{task_id}")
def get_task(task_id: str, request: Request):
    principal, bad = check_request(request)
    if bad:
        return bad
    t = load_task(principal, task_id)
    return reply(200, t) if t else err(404, "NOT_FOUND")


@router.get("/tasks")
def get_tasks(request: Request):
    principal, bad = check_request(request)
    if bad:
        return bad
    return reply(200, {"tasks": list_tasks(principal)})


@router.post("/tasks/{task_id}:cancel")
def cancel_task(task_id: str, request: Request):
    principal, bad = check_request(request)
    if bad:
        return bad
    with lock_for(("task", task_id)):  # same lock as the result continuation => exactly one wins
        t = load_task(principal, task_id)
        if not t:
            return err(404, "NOT_FOUND")
        if t["status"]["state"] in TERMINAL:
            return err(409, "TASK_NOT_CANCELABLE")
        t["status"] = {"state": "TASK_STATE_CANCELED", "timestamp": now()}
        save_task(principal, t)
        return reply(200, t)


app.include_router(router, prefix=BASE_PATH)














#d9dvFaTfedHP_zCGQqqggvanwGoVp-Iym4iyKlfPnac