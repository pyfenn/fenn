import pytest
from unittest.mock import MagicMock

from fenn.app import Fenn
from fenn.notification.notifier import Notifier
from fenn.notification.service import Service


class DummyService(Service):
    def __init__(self, name: str = "dummy"):
        self.name = name
        self.sent_messages = []

    def send_notification(self, message: str) -> None:
        self.sent_messages.append(message)


class ParameterlessService(Service):
    def __init__(self):
        self.sent_messages = []

    def send_notification(self, message: str) -> None:
        self.sent_messages.append(message)


def test_notifier_add_and_notify_instance():
    notifier = Notifier()
    service = DummyService("custom")
    notifier.add_service(service)

    assert notifier.get_services() == ["DummyService"]

    notifier.notify("Test alert")
    assert service.sent_messages == ["Test alert"]


def test_notifier_add_service_class():
    notifier = Notifier()
    notifier.add_service(ParameterlessService)
    assert notifier.get_services() == ["ParameterlessService"]

    notifier.notify("Class alert")
    assert notifier._services[0].sent_messages == ["Class alert"]


def test_notifier_remove_service_instance():
    notifier = Notifier()
    service = DummyService("to_remove")
    notifier.add_service(service)
    assert len(notifier.get_services()) == 1

    notifier.remove_service(service)
    assert len(notifier.get_services()) == 0


def test_notifier_remove_service_by_class():
    notifier = Notifier()
    service = DummyService("inst")
    notifier.add_service(service)
    notifier.remove_service(DummyService)
    assert len(notifier.get_services()) == 0


def test_notifier_raises_on_invalid_type():
    notifier = Notifier()
    with pytest.raises(TypeError, match="Expected a Service instance or subclass"):
        notifier.add_service("not a service")  # type: ignore


def test_app_wires_notifications_on_run(tmp_path):
    config = tmp_path / "fenn.yaml"
    config.write_text("dummy: test\n", encoding="utf-8")

    app = Fenn()
    app.disable_disclaimer()
    app.set_config_file(str(config))

    service = DummyService()
    app.register_notification_service(service)

    @app.entrypoint
    def run_fn(args):
        return 42

    result = app.run()
    assert result == 42
    assert len(service.sent_messages) == 2
    assert "Application starting" in service.sent_messages[0]
    assert "Application completed successfully" in service.sent_messages[1]


def test_app_notifies_on_run_failure(tmp_path):
    config = tmp_path / "fenn.yaml"
    config.write_text("dummy: test\n", encoding="utf-8")

    app = Fenn()
    app.disable_disclaimer()
    app.set_config_file(str(config))

    service = DummyService()
    app.register_notification_service(service)

    @app.entrypoint
    def fail_fn(args):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        app.run()

    assert len(service.sent_messages) == 2
    assert "Application starting" in service.sent_messages[0]
    assert "Application failed in entrypoint" in service.sent_messages[1]
