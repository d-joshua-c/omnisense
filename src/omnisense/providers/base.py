"""Abstract base for multimodal (omni) model providers."""

from abc import ABC, abstractmethod


class OmniProvider(ABC):
    """Interface for multimodal models that understand images, audio, and video."""

    @abstractmethod
    async def understand(self, *, media_path: str, mime_type: str, prompt: str) -> str:
        """Send media to the model and return the text response.

        Args:
            media_path: Local path to the media file.
            mime_type: MIME type of the media (e.g. 'image/png', 'audio/mp3', 'video/mp4').
            prompt: The instruction/question about the media.

        Returns:
            The model's text response.
        """
        ...
