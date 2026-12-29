"""Accounts, sessions, API keys, workspaces and OAuth (FR-PLT-02, FR-PLT-12, NFR-SEC-05).

- Passwords: stdlib `hashlib.scrypt` (N=2^14, r=8, p=1, 32-byte key) with a 16-byte per-user salt,
  stored as `scrypt$N$r$p$salt_b64$hash_b64`; compared in constant time.
- Sessions: opaque `des_…` tokens (256 bits); only `sha256(token)` is stored, with an expiry.
- API keys: `de_live_…` / `de_test_…` + 256 random bits; only `sha256(key)` and the last 4 chars are
  stored. Keys act as their user, in the workspace they were created for.
- Workspaces: every user gets a personal workspace (role owner). Roles: owner > editor > viewer.
- OAuth: `OAuthProvider` interface + a config-only OIDC provider; the token exchange is PENDING
  (needs the user's OAuth app registrations). `login_with_identity()` (link-or-create) is complete.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass, field
from typing import Any, Final, Literal, Protocol

from pydantic import BaseModel

from app.platform.db import epoch, platform_id, utc_now
from app.store.db import Database

Role = Literal["owner", "editor", "viewer"]
ROLE_RANK: Final[dict[str, int]] = {"viewer": 1, "editor": 2, "owner": 3}
SESSION_PREFIX: Final = "des_"
KEY_PREFIXES: Final = ("de_live_", "de_test_")
_EMAIL_RE: Final = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,255}\.[^@\s]{2,}$")
SCRYPT_N: Final = 2**14
SCRYPT_R: Final = 8
SCRYPT_P: Final = 1
MIN_PASSWORD: Final = 10


class AuthError(Exception):
    """`code`: unauthorized | forbidden | conflict | validation_failed | not_found | not_configured."""

    def __init__(self, code: str, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


# ---------------------------------------------------------------- hashing
def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=32)
    b64 = base64.b64encode
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${b64(salt).decode()}${b64(dk).decode()}"


def verify_password(password: str, stored: str | None) -> bool:
    if not stored:
        return False
    try:
        algo, n, r, p, salt_b64, hash_b64 = stored.split("$")
        if algo != "scrypt":
            return False
        expected = base64.b64decode(hash_b64)
        dk = hashlib.scrypt(
            password.encode(),
            salt=base64.b64decode(salt_b64),
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(expected),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(dk, expected)


def token_hash(token: str) -> str:
    """Tokens and keys carry 256 random bits, so a fast hash is sufficient (no rainbow tables)."""
    return hashlib.sha256(token.encode()).hexdigest()


def validate_email(email: str) -> str:
    email = email.strip().lower()
    if not _EMAIL_RE.match(email):
        raise AuthError("validation_failed", "Enter a valid email address (name@example.com).")
    return email


def validate_password(password: str) -> None:
    if len(password) < MIN_PASSWORD or len(password) > 256:
        raise AuthError(
            "validation_failed", f"Use a password of at least {MIN_PASSWORD} characters (at most 256)."
        )


# ---------------------------------------------------------------- records
class UserRec(BaseModel):
    id: str
    email: str
    display_name: str
    is_admin: bool
    training_opt_in: bool
    created_at: str


class WorkspaceRec(BaseModel):
    id: str
    name: str
    personal: bool
    created_by: str
    created_at: str
    role: str | None = None


class ApiKeyRec(BaseModel):
    id: str
    user_id: str
    workspace_id: str
    name: str
    mode: str
    last4: str
    created_at: str
    last_used_at: str | None
    revoked_at: str | None

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "mode": self.mode,
            "prefix": f"de_{self.mode}_",
            "last4": self.last4,
            "workspace_id": self.workspace_id,
            "created_at": self.created_at,
            "last_used_at": self.last_used_at,
            "revoked": self.revoked_at is not None,
        }


@dataclass
class Principal:
    """The authenticated caller of one request."""

    user_id: str
    email: str
    is_admin: bool
    auth: Literal["session", "api_key"]
    workspace_id: str  # active workspace (new projects land here)
    key_id: str | None = None
    key_mode: str | None = None
    session_id: str | None = None
    roles: dict[str, str] = field(default_factory=dict)  # workspace_id -> role

    @property
    def rate_key(self) -> str:
        return f"key:{self.key_id}" if self.key_id else f"user:{self.user_id}"

    def role_in(self, workspace_id: str) -> str | None:
        return self.roles.get(workspace_id)


def _user(row: Any) -> UserRec:
    return UserRec(
        id=row["id"],
        email=row["email"],
        display_name=row["display_name"],
        is_admin=bool(row["is_admin"]),
        training_opt_in=bool(row["training_opt_in"]),
        created_at=row["created_at"],
    )


def _key(row: Any) -> ApiKeyRec:
    return ApiKeyRec(**{k: row[k] for k in ApiKeyRec.model_fields})


# ---------------------------------------------------------------- service
class AccountService:
    def __init__(self, db: Database, *, session_ttl_s: int, admin_emails: set[str] | None = None) -> None:
        self.db = db
        self.session_ttl_s = session_ttl_s
        self.admin_emails = admin_emails or set()

    # ------------------------------------------------------------ users
    def create_user(self, email: str, password: str | None, display_name: str = "") -> UserRec:
        email = validate_email(email)
        if password is not None:
            validate_password(password)
        if self.db.one("SELECT id FROM platform_users WHERE email = ?", (email,)) is not None:
            raise AuthError("conflict", "An account with this email already exists. Sign in instead.", 409)
        uid = platform_id("usr")
        now = utc_now()
        with self.db.tx() as c:
            c.execute(
                "INSERT INTO platform_users(id, email, password_hash, display_name, is_admin, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    uid,
                    email,
                    hash_password(password) if password else None,
                    display_name.strip()[:100],
                    int(email in self.admin_emails),
                    now,
                ),
            )
            self._create_workspace(c, "Personal", uid, personal=True)
        return self.get_user(uid)

    def get_user(self, user_id: str) -> UserRec:
        row = self.db.one("SELECT * FROM platform_users WHERE id = ?", (user_id,))
        if row is None:
            raise AuthError("not_found", f"User '{user_id}' was not found.", 404)
        return _user(row)

    def find_user_by_email(self, email: str) -> UserRec | None:
        row = self.db.one("SELECT * FROM platform_users WHERE email = ?", (email.strip().lower(),))
        return None if row is None else _user(row)

    def set_training_opt_in(self, user_id: str, opt_in: bool) -> UserRec:
        self.db.execute("UPDATE platform_users SET training_opt_in = ? WHERE id = ?", (int(opt_in), user_id))
        return self.get_user(user_id)

    def authenticate(self, email: str, password: str) -> UserRec:
        row = self.db.one("SELECT * FROM platform_users WHERE email = ?", (email.strip().lower(),))
        stored = row["password_hash"] if row is not None else None
        if row is None:
            verify_password(password, _DUMMY_HASH)  # same work either way (no user enumeration by timing)
        if row is None or not verify_password(password, stored):
            raise AuthError("unauthorized", "Email or password is wrong. Check both and try again.", 401)
        return _user(row)

    def count_users(self) -> int:
        row = self.db.one("SELECT COUNT(*) AS n FROM platform_users")
        return int(row["n"]) if row else 0

    # ------------------------------------------------------------ sessions
    def create_session(self, user_id: str) -> tuple[str, float]:
        token = SESSION_PREFIX + secrets.token_urlsafe(32)
        expires = epoch() + self.session_ttl_s
        self.db.execute(
            "INSERT INTO platform_sessions(id, user_id, token_hash, created_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (platform_id("ses"), user_id, token_hash(token), utc_now(), expires),
        )
        return token, expires

    def revoke_session(self, token: str) -> None:
        self.db.execute("DELETE FROM platform_sessions WHERE token_hash = ?", (token_hash(token),))

    # ------------------------------------------------------------ api keys
    def create_api_key(
        self, user_id: str, workspace_id: str, name: str, mode: Literal["live", "test"] = "live"
    ) -> tuple[str, ApiKeyRec]:
        if mode not in ("live", "test"):
            raise AuthError("validation_failed", "mode must be 'live' or 'test'.")
        self.require_role(user_id, workspace_id, "editor")
        key = f"de_{mode}_" + secrets.token_urlsafe(32)
        kid = platform_id("key")
        self.db.execute(
            "INSERT INTO platform_api_keys(id, user_id, workspace_id, name, mode, key_hash, last4, "
            "created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                kid,
                user_id,
                workspace_id,
                name.strip()[:100] or "API key",
                mode,
                token_hash(key),
                key[-4:],
                utc_now(),
            ),
        )
        return key, self.get_api_key(user_id, kid)

    def get_api_key(self, user_id: str, key_id: str) -> ApiKeyRec:
        row = self.db.one("SELECT * FROM platform_api_keys WHERE id = ? AND user_id = ?", (key_id, user_id))
        if row is None:
            raise AuthError(
                "not_found", f"API key '{key_id}' was not found. List your keys with GET /keys.", 404
            )
        return _key(row)

    def list_api_keys(self, user_id: str) -> list[ApiKeyRec]:
        rows = self.db.all(
            "SELECT * FROM platform_api_keys WHERE user_id = ? AND revoked_at IS NULL ORDER BY id DESC",
            (user_id,),
        )
        return [_key(r) for r in rows]

    def revoke_api_key(self, user_id: str, key_id: str) -> None:
        self.get_api_key(user_id, key_id)
        self.db.execute(
            "UPDATE platform_api_keys SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL",
            (utc_now(), key_id),
        )

    # ------------------------------------------------------------ token resolution
    def resolve_token(self, token: str) -> Principal | None:
        """Bearer token (session or API key) -> Principal, or None when unknown/expired/revoked."""
        h = token_hash(token)
        if token.startswith(KEY_PREFIXES):
            row = self.db.one(
                "SELECT k.id AS kid, k.workspace_id, k.mode, u.* FROM platform_api_keys k "
                "JOIN platform_users u ON u.id = k.user_id WHERE k.key_hash = ? AND k.revoked_at IS NULL",
                (h,),
            )
            if row is None:
                return None
            self.db.execute(
                "UPDATE platform_api_keys SET last_used_at = ? WHERE id = ?", (utc_now(), row["kid"])
            )
            roles = self.roles(row["id"])
            ws = row["workspace_id"] if row["workspace_id"] in roles else self.personal_workspace(row["id"])
            return Principal(
                user_id=row["id"],
                email=row["email"],
                is_admin=bool(row["is_admin"]),
                auth="api_key",
                workspace_id=ws,
                key_id=row["kid"],
                key_mode=row["mode"],
                roles=roles,
            )
        if token.startswith(SESSION_PREFIX):
            row = self.db.one(
                "SELECT s.id AS sid, s.expires_at, u.* FROM platform_sessions s "
                "JOIN platform_users u ON u.id = s.user_id WHERE s.token_hash = ?",
                (h,),
            )
            if row is None:
                return None
            if float(row["expires_at"]) < epoch():
                self.db.execute("DELETE FROM platform_sessions WHERE id = ?", (row["sid"],))
                return None
            return Principal(
                user_id=row["id"],
                email=row["email"],
                is_admin=bool(row["is_admin"]),
                auth="session",
                workspace_id=self.personal_workspace(row["id"]),
                session_id=row["sid"],
                roles=self.roles(row["id"]),
            )
        return None

    # ------------------------------------------------------------ workspaces
    def _create_workspace(self, c: Any, name: str, user_id: str, *, personal: bool) -> str:
        wid = platform_id("wsp")
        now = utc_now()
        c.execute(
            "INSERT INTO platform_workspaces(id, name, personal, created_by, created_at) VALUES (?, "
            "?, ?, ?, ?)",
            (wid, name.strip()[:100] or "Workspace", int(personal), user_id, now),
        )
        c.execute(
            "INSERT INTO platform_members(workspace_id, user_id, role, created_at) VALUES (?, ?, 'owner', ?)",
            (wid, user_id, now),
        )
        return wid

    def create_workspace(self, user_id: str, name: str) -> WorkspaceRec:
        with self.db.tx() as c:
            wid = self._create_workspace(c, name, user_id, personal=False)
        return self.get_workspace(wid, user_id)

    def get_workspace(self, workspace_id: str, user_id: str | None = None) -> WorkspaceRec:
        row = self.db.one("SELECT * FROM platform_workspaces WHERE id = ?", (workspace_id,))
        if row is None:
            raise AuthError("not_found", f"Workspace '{workspace_id}' was not found.", 404)
        role = self.roles(user_id).get(workspace_id) if user_id else None
        return WorkspaceRec(
            id=row["id"],
            name=row["name"],
            personal=bool(row["personal"]),
            created_by=row["created_by"],
            created_at=row["created_at"],
            role=role,
        )

    def list_workspaces(self, user_id: str) -> list[WorkspaceRec]:
        rows = self.db.all(
            "SELECT w.*, m.role FROM platform_workspaces w JOIN platform_members m ON m.workspace_id = w.id "
            "WHERE m.user_id = ? ORDER BY w.personal DESC, w.id",
            (user_id,),
        )
        return [
            WorkspaceRec(
                id=r["id"],
                name=r["name"],
                personal=bool(r["personal"]),
                created_by=r["created_by"],
                created_at=r["created_at"],
                role=r["role"],
            )
            for r in rows
        ]

    def personal_workspace(self, user_id: str) -> str:
        row = self.db.one(
            "SELECT w.id FROM platform_workspaces w JOIN platform_members m ON m.workspace_id = w.id "
            "WHERE m.user_id = ? AND w.personal = 1 AND w.created_by = ? LIMIT 1",
            (user_id, user_id),
        )
        if row is None:  # e.g. account created before personal workspaces: create one lazily
            with self.db.tx() as c:
                return self._create_workspace(c, "Personal", user_id, personal=True)
        return str(row["id"])

    def roles(self, user_id: str | None) -> dict[str, str]:
        if not user_id:
            return {}
        rows = self.db.all("SELECT workspace_id, role FROM platform_members WHERE user_id = ?", (user_id,))
        return {r["workspace_id"]: r["role"] for r in rows}

    def require_role(self, user_id: str, workspace_id: str, role: Role) -> None:
        have = self.roles(user_id).get(workspace_id)
        if have is None:
            raise AuthError("not_found", f"Workspace '{workspace_id}' was not found.", 404)
        if ROLE_RANK[have] < ROLE_RANK[role]:
            raise AuthError(
                "forbidden",
                f"This needs the {role} role in workspace {workspace_id}; you are {have}. "
                "Ask a workspace owner to change your role.",
                403,
            )

    def members(self, workspace_id: str) -> list[dict[str, Any]]:
        rows = self.db.all(
            "SELECT m.user_id, m.role, m.created_at, u.email FROM platform_members m "
            "JOIN platform_users u ON u.id = m.user_id WHERE m.workspace_id = ? ORDER BY m.created_at",
            (workspace_id,),
        )
        return [dict(r) for r in rows]

    def set_member(self, actor_id: str, workspace_id: str, email: str, role: Role) -> dict[str, Any]:
        self.require_role(actor_id, workspace_id, "owner")
        if role not in ROLE_RANK:
            raise AuthError("validation_failed", "role must be owner, editor or viewer.")
        ws = self.get_workspace(workspace_id)
        if ws.personal:
            raise AuthError(
                "bad_request", "Personal workspaces have one member. Create a team workspace first."
            )
        user = self.find_user_by_email(email)
        if user is None:
            raise AuthError("not_found", f"No account uses {email}. Ask them to sign up first.", 404)
        with self.db.tx() as c:
            c.execute(
                "INSERT INTO platform_members(workspace_id, user_id, role, created_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(workspace_id, user_id) DO UPDATE SET role = excluded.role",
                (workspace_id, user.id, role, utc_now()),
            )
            self._ensure_owner(c, workspace_id)
        return {"user_id": user.id, "email": user.email, "role": role}

    def remove_member(self, actor_id: str, workspace_id: str, user_id: str) -> None:
        if actor_id != user_id:
            self.require_role(actor_id, workspace_id, "owner")
        with self.db.tx() as c:
            c.execute(
                "DELETE FROM platform_members WHERE workspace_id = ? AND user_id = ?", (workspace_id, user_id)
            )
            self._ensure_owner(c, workspace_id)

    @staticmethod
    def _ensure_owner(c: Any, workspace_id: str) -> None:
        n = c.execute(
            "SELECT COUNT(*) AS n FROM platform_members WHERE workspace_id = ? AND role = 'owner'",
            (workspace_id,),
        ).fetchone()["n"]
        if int(n) == 0:
            raise AuthError(
                "conflict", "A workspace needs at least one owner. Make someone else owner first.", 409
            )

    # ------------------------------------------------------------ OAuth (exchange PENDING)
    def login_with_identity(self, identity: OAuthIdentity) -> UserRec:
        """Link-or-create: a known (provider, subject) signs in; a verified email links to an existing
        account; otherwise a new password-less account is created."""
        row = self.db.one(
            "SELECT user_id FROM platform_oauth_identities WHERE provider = ? AND subject = ?",
            (identity.provider, identity.subject),
        )
        if row is not None:
            return self.get_user(row["user_id"])
        if not identity.email_verified:
            raise AuthError("forbidden", "The identity provider did not verify this email address.", 403)
        user = self.find_user_by_email(identity.email) or self.create_user(
            identity.email, None, identity.name
        )
        self.db.execute(
            "INSERT INTO platform_oauth_identities(provider, subject, user_id, created_at) VALUES "
            "(?, ?, ?, ?)",
            (identity.provider, identity.subject, user.id, utc_now()),
        )
        return user


_DUMMY_HASH: Final = "scrypt$16384$8$1$AAAAAAAAAAAAAAAAAAAAAA==$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="


# ---------------------------------------------------------------- OAuth
class OAuthIdentity(BaseModel):
    provider: str
    subject: str
    email: str
    email_verified: bool = False
    name: str = ""


class OAuthProvider(Protocol):
    name: str

    def authorize_url(self, state: str, redirect_uri: str) -> str: ...

    def exchange_code(self, code: str, redirect_uri: str) -> OAuthIdentity: ...


@dataclass(frozen=True)
class OIDCProviderConfig:
    name: str
    authorize_endpoint: str
    token_endpoint: str
    scopes: str = "openid email profile"


KNOWN_PROVIDERS: Final[dict[str, OIDCProviderConfig]] = {
    "google": OIDCProviderConfig(
        "google", "https://accounts.google.com/o/oauth2/v2/auth", "https://oauth2.googleapis.com/token"
    ),
    "github": OIDCProviderConfig(
        "github",
        "https://github.com/login/oauth/authorize",
        "https://github.com/login/oauth/access_token",
        scopes="read:user user:email",
    ),
}


class ConfiguredOIDCProvider:
    """Builds the authorize URL from config. PENDING: client id/secret (the user's OAuth app
    registration) and the server-side code exchange — `exchange_code` raises `not_configured`."""

    def __init__(self, config: OIDCProviderConfig, client_id: str | None) -> None:
        self.name = config.name
        self.config = config
        self.client_id = client_id

    @property
    def configured(self) -> bool:
        return bool(self.client_id)

    def authorize_url(self, state: str, redirect_uri: str) -> str:
        from urllib.parse import urlencode

        if not self.client_id:
            raise AuthError("not_configured", f"OAuth with {self.name} is not configured yet (PENDING).", 501)
        q = {
            "client_id": self.client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": self.config.scopes,
            "state": state,
        }
        return f"{self.config.authorize_endpoint}?{urlencode(q)}"

    def exchange_code(self, code: str, redirect_uri: str) -> OAuthIdentity:
        raise AuthError(
            "not_configured",
            f"Signing in with {self.name} is not available yet: the OAuth app registration is PENDING. "
            "Use email and password.",
            501,
        )


def oauth_providers(names: list[str]) -> dict[str, ConfiguredOIDCProvider]:
    import os

    out: dict[str, ConfiguredOIDCProvider] = {}
    for n in names:
        cfg = KNOWN_PROVIDERS.get(n)
        if cfg is not None:
            out[n] = ConfiguredOIDCProvider(cfg, os.environ.get(f"DE_OAUTH_{n.upper()}_CLIENT_ID"))
    return out
