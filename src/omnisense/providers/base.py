"""Abstract base for multimodal (omni) model providers."""

from abc import ABC, abstractmethod


class OmniProvider(ABC):
    """Interface for multimodal models that understand images, audio, and video."""

    @abstractmethod
    async def understand(self, *, files: list[tuple[str, str]], prompt: str) -> str:
        """Send one or more media files to the model and return the text response.

        Args:
            files: List of (file_path, mime_type) tuples.  One or more entries.
            prompt: The instruction/question about the media.

        Returns:
            The model's text response.
        """
        ...
