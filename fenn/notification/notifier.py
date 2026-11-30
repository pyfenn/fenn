from collections.abc import Iterable

from fenn.logging import logger

from .service import Service


class Notifier:
    """Central notification manager that handles multiple notification services."""

    def __init__(self) -> None:
        """Initialize the notifier with an empty list of services."""
        self._services: list[Service] = []

    def add_services(
        self,
        services: Iterable[Service | type[Service]],
    ) -> None:
        """
        Add a list of notification services.

        Example:
            app.register_notification_services([Discord("https://..."), Telegram("token", "chat_id")])
        """

        for service in services:
            self.add_service(service)

    def add_service(self, service: Service | type[Service]) -> None:
        """Add a notification service.

        Args:
            service: A Service instance or a Service class implementing the Service interface.
        """
        if isinstance(service, Service):
            self._services.append(service)
        elif isinstance(service, type) and issubclass(service, Service):
            self._services.append(service())
        else:
            raise TypeError(
                f"Expected a Service instance or subclass, got {type(service).__name__}"
            )

    def remove_service(self, service: Service | type[Service]) -> None:
        """Remove a notification service.

        Args:
            service: The service instance or class to remove.

        Raises:
            ValueError: If the service is not found.
        """
        if isinstance(service, Service):
            try:
                self._services.remove(service)
            except ValueError as err:
                raise ValueError(
                    f"Service {service.__class__.__name__} not found in services list"
                ) from err
        elif isinstance(service, type) and issubclass(service, Service):
            to_remove = [s for s in self._services if isinstance(s, service)]
            if not to_remove:
                raise ValueError(
                    f"Service {service.__name__} not found in services list"
                )
            for s in to_remove:
                self._services.remove(s)
        else:
            raise TypeError(
                f"Expected a Service instance or subclass, got {type(service).__name__}"
            )

    def notify(self, message: str) -> None:
        """Send notification to all registered services.

        Args:
            message: The message to send.
        """
        if not self._services:
            return

        for service in self._services:
            try:
                service.send_notification(message)
                logger.info(
                    "Successfully sent notification via %s", service.__class__.__name__
                )
            except Exception as e:
                logger.error(
                    "Failed to send notification via %s: %s",
                    service.__class__.__name__,
                    e,
                )

    def get_services(self) -> list[str]:
        """Get list of registered service names.

        Returns:
            List of service class names.
        """
        return [service.__class__.__name__ for service in self._services]

    def clear_services(self) -> None:
        """Remove all registered services."""
        self._services.clear()
