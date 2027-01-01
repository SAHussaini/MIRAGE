from setuptools import setup, find_packages

setup(
    name="mirage",
    version="0.1.0",
    description="MIRAGE: The Illusion of Visual Understanding in Vision-Language Models",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "pandas>=2.0",
        "pyarrow>=14.0",
        "Pillow>=10.0",
        "python-dotenv>=1.0",
        "openai>=1.30",
        "google-genai>=1.0",
        "anthropic>=0.34",
        "numpy>=1.24",
        "torch",
        "transformers",
        "llmcompressor",
        "compressed-tensors",
        "datasets",
        "qwen-vl-utils",
        "torchvision"
    ],
)
