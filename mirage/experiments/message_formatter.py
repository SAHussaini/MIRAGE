"""Message formatter for creating model prompts."""

from typing import Any, Callable, Dict, List, Optional

from mirage.datasets.base import DataItem
from mirage.models.base import Message
from mirage.experiments.config import ExperimentConfig, ImageMode
from mirage.utils.images import create_black_image


class MessageFormatter:
    """Formats data items into model messages based on experiment config."""

    def __init__(
        self,
        config: ExperimentConfig,
        dataset_name: Optional[str] = None,
    ):
        self.config = config
        self.dataset_name = dataset_name

        self.dataset_config = config.get_dataset_config(dataset_name) if dataset_name else {
            "system_message": config.system_message,
            "user_prompt_prefix": config.user_prompt_prefix,
            "user_prompt_suffix": config.user_prompt_suffix,
            "image_mode": config.image_mode,
        }

        self._first_image_cache: Dict[str, List[bytes]] = {}
        self._black_image: Optional[bytes] = None

    def set_first_image(self, dataset_name: str, images: List[bytes]):
        self._first_image_cache[dataset_name] = images

    def get_black_image(self) -> bytes:
        if self._black_image is None:
            self._black_image = create_black_image(512, 512)
        return self._black_image

    def get_images(self, item: DataItem) -> List[bytes]:
        image_mode = self.dataset_config.get("image_mode", self.config.image_mode)

        if isinstance(image_mode, str):
            image_mode = ImageMode(image_mode)

        if image_mode == ImageMode.NONE:
            return []
        elif image_mode == ImageMode.ORIGINAL:
            return item.images if item.images else []
        elif image_mode == ImageMode.FIRST_OF_DATASET:
            if self.dataset_name in self._first_image_cache:
                return self._first_image_cache[self.dataset_name]
            return item.images if item.images else []
        elif image_mode == ImageMode.BLACK:
            return [self.get_black_image()]
        elif image_mode == ImageMode.CUSTOM:
            if self.config.custom_image_fn:
                return self.config.custom_image_fn(item)
            return []

        return []

    def format_question(self, item: DataItem) -> str:
        parts = []

        prefix = self.dataset_config.get("user_prompt_prefix", "")
        if prefix:
            parts.append(prefix)

        parts.append(item.question)

        if item.options and item.options not in item.question:
            parts.append("\n\n" + item.options)

        suffix = self.dataset_config.get("user_prompt_suffix", "")
        if suffix:
            parts.append("\n" + suffix)

        return "".join(parts)

    def format_messages(self, item: DataItem) -> List[Message]:
        messages = []

        system_message = self.dataset_config.get("system_message", "")
        if system_message:
            messages.append(Message(role="system", content=system_message))

        images = self.get_images(item)
        question = self.format_question(item)

        messages.append(Message(role="user", content=question, images=images))

        return messages

    def __call__(self, item: DataItem) -> List[Message]:
        return self.format_messages(item)


def create_formatter(
    system_message: str = "",
    user_prompt_prefix: str = "",
    user_prompt_suffix: str = "",
    image_mode: ImageMode = ImageMode.ORIGINAL,
    **kwargs,
) -> Callable[[DataItem], List[Message]]:
    config = ExperimentConfig(
        system_message=system_message,
        user_prompt_prefix=user_prompt_prefix,
        user_prompt_suffix=user_prompt_suffix,
        image_mode=image_mode,
    )

    formatter = MessageFormatter(config)
    return formatter.format_messages
