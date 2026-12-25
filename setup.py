from pathlib import Path

from setuptools import setup, find_packages

readme = Path(__file__).with_name("README.md")

setup(
    name="inerb",
    version="1.0.0",
    author="Ruthik garapati",
    author_email="garapatiruthik@gmail.com",
    description="Experimental facial-feature image classification demo",
    license="MIT",
    long_description=readme.read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url="https://github.com/garapatiruthik/Facial-Intoxication-detection",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    include_package_data=True,
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    python_requires=">=3.11,<3.13",
    install_requires=[
        "streamlit==1.60.0",
        "uvicorn>=0.52.0",
        "mediapipe==0.10.21",
        "opencv-python-headless",
        "scikit-learn==1.9.1",
        "joblib",
        "numpy",
        "pandas",
        "pyyaml",
        "pillow",
        "matplotlib",
    ],
    entry_points={
        "console_scripts": [
            "inerb-train=ineb.model:main_train",
            "inerb-predict=ineb.model:main_predict",
        ],
    },
)
