"""
Tests for POST /api/weixin/send input validation and audit logging.

Covers:
- chat_id validation (empty, wrong format)
- message validation (empty, too long)
- Content-Type enforcement
- Structured audit log output
"""

import logging
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import Platform, PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.platforms.base import SendResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_adapter(api_key: str = "") -> APIServerAdapter:
    """Create an adapter with optional API key."""
    extra = {}
    if api_key:
        extra["key"] = api_key
    config = PlatformConfig(enabled=True, extra=extra)
    return APIServerAdapter(config)


def _create_app(adapter: APIServerAdapter, *, with_profile_route: bool = False) -> web.Application:
    """Create a minimal aiohttp app with just the weixin send endpoint."""
    app = web.Application()
    app["api_server_adapter"] = adapter
    app.router.add_post("/api/weixin/send", adapter._handle_weixin_send)
    if with_profile_route:
        app.router.add_post("/p/{profile}/api/weixin/send", adapter._handle_weixin_send)
    return app


def _fake_weixin_adapter(*, success: bool = True, message_id: str = "mid-123",
                          error: str = "") -> MagicMock:
    """Create a mock WeixinAdapter."""
    adapter = MagicMock()
    adapter.send = AsyncMock(return_value=SendResult(
        success=success, message_id=message_id, error=error,
    ))
    return adapter


VALID_CHAT_ID = "user123@im.wechat"
VALID_GROUP_ID = "group456@chatroom"
VALID_MESSAGE = "hello"


# ---------------------------------------------------------------------------
# Tests: Content-Type
# ---------------------------------------------------------------------------


class TestContentType:
    @pytest.mark.asyncio
    async def test_rejects_non_json_content_type(self):
        adapter = _make_adapter()
        app = _create_app(adapter)

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/weixin/send",
                data="not json",
                headers={"Content-Type": "text/plain"},
            )
            body = await resp.json()

        assert resp.status == 415
        assert "application/json" in body["error"]

    @pytest.mark.asyncio
    async def test_accepts_json_content_type(self):
        adapter = _make_adapter()
        wx = _fake_weixin_adapter()
        adapter._peer_adapters[Platform.WEIXIN] = wx
        app = _create_app(adapter)

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/weixin/send",
                json={"chat_id": VALID_CHAT_ID, "message": VALID_MESSAGE},
            )
            body = await resp.json()

        assert resp.status == 200
        assert body["success"] is True


# ---------------------------------------------------------------------------
# Tests: chat_id validation
# ---------------------------------------------------------------------------


class TestChatIdValidation:
    @pytest.mark.asyncio
    async def test_missing_chat_id(self):
        adapter = _make_adapter()
        app = _create_app(adapter)

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/weixin/send",
                json={"message": "hello"},
            )
            body = await resp.json()

        assert resp.status == 400
        assert "required" in body["error"].lower()

    @pytest.mark.asyncio
    async def test_empty_chat_id(self):
        adapter = _make_adapter()
        app = _create_app(adapter)

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/weixin/send",
                json={"chat_id": "", "message": "hello"},
            )
            body = await resp.json()

        assert resp.status == 400
        assert "required" in body["error"].lower()

    @pytest.mark.asyncio
    async def test_invalid_chat_id_format_no_at_suffix(self):
        adapter = _make_adapter()
        app = _create_app(adapter)

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/weixin/send",
                json={"chat_id": "user123", "message": "hello"},
            )
            body = await resp.json()

        assert resp.status == 400
        assert "@im.wechat" in body["error"] or "@chatroom" in body["error"]

    @pytest.mark.asyncio
    async def test_invalid_chat_id_wrong_suffix(self):
        adapter = _make_adapter()
        app = _create_app(adapter)

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/weixin/send",
                json={"chat_id": "user@slack.com", "message": "hello"},
            )
            body = await resp.json()

        assert resp.status == 400
        assert "@im.wechat" in body["error"] or "@chatroom" in body["error"]

    @pytest.mark.asyncio
    async def test_valid_im_wechat_id(self):
        adapter = _make_adapter()
        wx = _fake_weixin_adapter()
        adapter._peer_adapters[Platform.WEIXIN] = wx
        app = _create_app(adapter)

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/weixin/send",
                json={"chat_id": VALID_CHAT_ID, "message": VALID_MESSAGE},
            )
            body = await resp.json()

        assert resp.status == 200
        wx.send.assert_awaited_once_with(chat_id=VALID_CHAT_ID, content=VALID_MESSAGE)

    @pytest.mark.asyncio
    async def test_valid_chatroom_id(self):
        adapter = _make_adapter()
        wx = _fake_weixin_adapter()
        adapter._peer_adapters[Platform.WEIXIN] = wx
        app = _create_app(adapter)

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/weixin/send",
                json={"chat_id": VALID_GROUP_ID, "message": VALID_MESSAGE},
            )
            body = await resp.json()

        assert resp.status == 200
        wx.send.assert_awaited_once_with(chat_id=VALID_GROUP_ID, content=VALID_MESSAGE)


# ---------------------------------------------------------------------------
# Tests: message validation
# ---------------------------------------------------------------------------


class TestMessageValidation:
    @pytest.mark.asyncio
    async def test_missing_message(self):
        adapter = _make_adapter()
        app = _create_app(adapter)

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/weixin/send",
                json={"chat_id": VALID_CHAT_ID},
            )
            body = await resp.json()

        assert resp.status == 400
        assert "required" in body["error"].lower()

    @pytest.mark.asyncio
    async def test_empty_message(self):
        adapter = _make_adapter()
        app = _create_app(adapter)

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/weixin/send",
                json={"chat_id": VALID_CHAT_ID, "message": ""},
            )
            body = await resp.json()

        assert resp.status == 400
        assert "required" in body["error"].lower()

    @pytest.mark.asyncio
    async def test_message_too_long(self):
        adapter = _make_adapter()
        app = _create_app(adapter)

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/weixin/send",
                json={"chat_id": VALID_CHAT_ID, "message": "x" * 4097},
            )
            body = await resp.json()

        assert resp.status == 400
        assert "4096" in body["error"]

    @pytest.mark.asyncio
    async def test_message_at_max_length_accepted(self):
        adapter = _make_adapter()
        wx = _fake_weixin_adapter()
        adapter._peer_adapters[Platform.WEIXIN] = wx
        app = _create_app(adapter)

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/weixin/send",
                json={"chat_id": VALID_CHAT_ID, "message": "x" * 4096},
            )
            body = await resp.json()

        assert resp.status == 200
        assert body["success"] is True


# ---------------------------------------------------------------------------
# Tests: audit logging
# ---------------------------------------------------------------------------


class TestAuditLogging:
    @pytest.mark.asyncio
    async def test_audit_log_on_success(self, caplog):
        adapter = _make_adapter()
        wx = _fake_weixin_adapter(success=True, message_id="mid-99")
        adapter._peer_adapters[Platform.WEIXIN] = wx
        app = _create_app(adapter)

        with caplog.at_level(logging.INFO, logger="gateway.platforms.api_server"):
            async with TestClient(TestServer(app)) as cli:
                resp = await cli.post(
                    "/api/weixin/send",
                    json={"chat_id": VALID_CHAT_ID, "message": "test msg"},
                )

        assert resp.status == 200

        # Find the audit log line
        audit_lines = [r.message for r in caplog.records
                       if "[weixin-send-audit]" in r.message]
        assert len(audit_lines) == 1
        line = audit_lines[0]
        assert "caller=" in line
        assert "chat=user***chat" in line  # masked: first 4 + last 4 of "user123@im.wechat"
        assert "len=8" in line
        assert "result=ok" in line

    @pytest.mark.asyncio
    async def test_audit_log_uses_x_forwarded_for(self, caplog):
        adapter = _make_adapter()
        wx = _fake_weixin_adapter(success=True, message_id="msg-1")
        adapter._peer_adapters[Platform.WEIXIN] = wx
        app = _create_app(adapter)

        with caplog.at_level(logging.INFO, logger="gateway.platforms.api_server"):
            async with TestClient(TestServer(app)) as cli:
                resp = await cli.post(
                    "/api/weixin/send",
                    json={"chat_id": VALID_CHAT_ID, "message": "test"},
                    headers={"X-Forwarded-For": "203.0.113.1, 10.0.0.1"},
                )

        assert resp.status == 200

        audit_lines = [r.message for r in caplog.records
                       if "[weixin-send-audit]" in r.message]
        assert len(audit_lines) == 1
        assert "caller=203.0.113.1" in audit_lines[0]

    @pytest.mark.asyncio
    async def test_audit_log_on_auth_failed(self, caplog):
        adapter = _make_adapter()
        adapter._api_key = "correct-key"
        app = _create_app(adapter)

        with caplog.at_level(logging.INFO, logger="gateway.platforms.api_server"):
            async with TestClient(TestServer(app)) as cli:
                resp = await cli.post(
                    "/api/weixin/send",
                    json={"chat_id": VALID_CHAT_ID, "message": "test"},
                    headers={"Authorization": "Bearer wrong-key"},
                )

        assert resp.status == 401

        audit_lines = [r.message for r in caplog.records
                       if "[weixin-send-audit]" in r.message]
        assert len(audit_lines) == 1
        assert "result=auth_failed" in audit_lines[0]
        assert "caller=" in audit_lines[0]

    @pytest.mark.asyncio
    async def test_audit_log_on_failure(self, caplog):
        adapter = _make_adapter()
        wx = _fake_weixin_adapter(success=False, error="timeout")
        adapter._peer_adapters[Platform.WEIXIN] = wx
        app = _create_app(adapter)

        with caplog.at_level(logging.INFO, logger="gateway.platforms.api_server"):
            async with TestClient(TestServer(app)) as cli:
                resp = await cli.post(
                    "/api/weixin/send",
                    json={"chat_id": VALID_CHAT_ID, "message": "fail msg"},
                )

        assert resp.status == 502

        audit_lines = [r.message for r in caplog.records
                       if "[weixin-send-audit]" in r.message]
        assert len(audit_lines) == 1
        line = audit_lines[0]
        assert "result=send_failed" in line
        assert "error=timeout" in line

    @pytest.mark.asyncio
    async def test_audit_log_on_adapter_unavailable(self, caplog):
        adapter = _make_adapter()
        # No weixin adapter registered
        app = _create_app(adapter)

        with caplog.at_level(logging.INFO, logger="gateway.platforms.api_server"):
            async with TestClient(TestServer(app)) as cli:
                resp = await cli.post(
                    "/api/weixin/send",
                    json={"chat_id": VALID_CHAT_ID, "message": "test"},
                )

        assert resp.status == 503

        audit_lines = [r.message for r in caplog.records
                       if "[weixin-send-audit]" in r.message]
        assert len(audit_lines) == 1
        assert "result=adapter_unavailable" in audit_lines[0]

    @pytest.mark.asyncio
    async def test_audit_log_on_exception(self, caplog):
        adapter = _make_adapter()
        wx = MagicMock()
        wx.send = AsyncMock(side_effect=RuntimeError("connection lost"))
        adapter._peer_adapters[Platform.WEIXIN] = wx
        app = _create_app(adapter)

        with caplog.at_level(logging.INFO, logger="gateway.platforms.api_server"):
            async with TestClient(TestServer(app)) as cli:
                resp = await cli.post(
                    "/api/weixin/send",
                    json={"chat_id": VALID_CHAT_ID, "message": "boom"},
                )

        assert resp.status == 500

        audit_lines = [r.message for r in caplog.records
                       if "[weixin-send-audit]" in r.message]
        assert len(audit_lines) == 1
        assert "result=exception" in audit_lines[0]
        assert "connection lost" in audit_lines[0]

    @pytest.mark.asyncio
    async def test_audit_log_never_contains_message_content(self, caplog):
        """Privacy: the message body must not appear in any log line."""
        adapter = _make_adapter()
        wx = _fake_weixin_adapter()
        adapter._peer_adapters[Platform.WEIXIN] = wx
        app = _create_app(adapter)
        secret = "super-secret-password-12345"

        with caplog.at_level(logging.DEBUG, logger="gateway.platforms.api_server"):
            async with TestClient(TestServer(app)) as cli:
                await cli.post(
                    "/api/weixin/send",
                    json={"chat_id": VALID_CHAT_ID, "message": secret},
                )

        for record in caplog.records:
            assert secret not in record.message, (
                f"Message content leaked in log: {record.message}"
            )


class TestJsonShapeValidation:
    """JSON body must be an object with string fields."""

    @pytest.mark.asyncio
    async def test_array_body_returns_400(self):
        adapter = _make_adapter()
        app = _create_app(adapter)

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/weixin/send",
                data=b'[1, 2, 3]',
                headers={"Content-Type": "application/json"},
            )
            body = await resp.json()

        assert resp.status == 400
        assert "object" in body["error"].lower()

    @pytest.mark.asyncio
    async def test_scalar_body_returns_400(self):
        adapter = _make_adapter()
        app = _create_app(adapter)

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/weixin/send",
                data=b'"just a string"',
                headers={"Content-Type": "application/json"},
            )
            body = await resp.json()

        assert resp.status == 400
        assert "object" in body["error"].lower()

    @pytest.mark.asyncio
    async def test_non_string_chat_id_returns_400(self):
        adapter = _make_adapter()
        app = _create_app(adapter)

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/weixin/send",
                json={"chat_id": 12345, "message": "hello"},
            )
            body = await resp.json()

        assert resp.status == 400
        assert "string" in body["error"].lower()

    @pytest.mark.asyncio
    async def test_non_string_message_returns_400(self):
        adapter = _make_adapter()
        app = _create_app(adapter)

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/weixin/send",
                json={"chat_id": "wxid_test@im.wechat", "message": 12345},
            )
            body = await resp.json()

        assert resp.status == 400
        assert "string" in body["error"].lower()

    @pytest.mark.asyncio
    async def test_null_chat_id_returns_400(self):
        adapter = _make_adapter()
        app = _create_app(adapter)

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/weixin/send",
                json={"chat_id": None, "message": "hello"},
            )
            body = await resp.json()

        assert resp.status == 400
        assert "required" in body["error"].lower()


class TestProfileAdapterResolution:
    """Named-profile requests resolve Weixin adapter from _profile_adapters."""

    @pytest.mark.asyncio
    async def test_profile_adapter_used_when_available(self):
        """When /p/{profile}/api/weixin/send is used, adapter comes from _profile_adapters."""
        from unittest.mock import MagicMock

        default_adapter = _make_adapter()
        default_adapter.send = AsyncMock(return_value=MagicMock(success=True, message_id="default-msg", error=None))

        profile_adapter = _make_adapter()
        profile_adapter.send = AsyncMock(return_value=MagicMock(success=True, message_id="profile-msg", error=None))

        app = _create_app(default_adapter, with_profile_route=True)

        mock_runner = MagicMock()
        mock_runner._profile_adapters = {"test-profile": {Platform.WEIXIN: profile_adapter}}
        default_adapter.gateway_runner = mock_runner

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/p/test-profile/api/weixin/send",
                json={"chat_id": VALID_CHAT_ID, "message": "hello"},
            )
            body = await resp.json()

        assert resp.status == 200
        assert body["message_id"] == "profile-msg"
        profile_adapter.send.assert_awaited_once()
        default_adapter.send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_falls_back_to_default_when_profile_missing(self):
        """When profile has no Weixin adapter, falls back to _peer_adapters."""
        wx = MagicMock()
        wx.send = AsyncMock(return_value=MagicMock(success=True, message_id="default-msg", error=None))

        default_adapter = _make_adapter()
        default_adapter._peer_adapters[Platform.WEIXIN] = wx

        app = _create_app(default_adapter, with_profile_route=True)

        mock_runner = MagicMock()
        mock_runner._profile_adapters = {}
        default_adapter.gateway_runner = mock_runner

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/p/unknown-profile/api/weixin/send",
                json={"chat_id": VALID_CHAT_ID, "message": "hello"},
            )
            body = await resp.json()

        assert resp.status == 200
        assert body["message_id"] == "default-msg"
        wx.send.assert_awaited_once()
