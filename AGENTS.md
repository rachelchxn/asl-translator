# AGENTS.md

## Cursor Cloud specific instructions

### Project overview
ASL (American Sign Language) Translator — a Python/Jupyter ML project that uses MediaPipe hand landmark detection and scikit-learn classifiers to recognize ASL alphabet letters from images. The entire pipeline lives in `main.ipynb`.

### Key dependency constraints
- **mediapipe 0.10.14** requires `protobuf>=4.25.3,<5`. Newer mediapipe versions (0.10.15+) removed `mediapipe.solutions`, breaking the notebook's API usage.
- **tensorflow 2.16.2** is used for compatibility with the protobuf<5 constraint. TensorFlow is imported but never used in the notebook; it exists only as a dependency.
- **opencv-python-headless** is installed instead of `opencv-python` since there is no display server in the cloud VM. All `cv2.imshow()` / `cv2.VideoCapture(0)` calls (webcam/GUI cells) will fail in this environment—skip those cells.
- Pin `jax==0.4.26` / `jaxlib==0.4.26` to avoid ml_dtypes version conflicts between tensorflow and jax.

### Running the project
- Start Jupyter: `jupyter-notebook --no-browser --port=8888 --ip=0.0.0.0 --ServerApp.token='' --notebook-dir=/workspace`
  (requires `$HOME/.local/bin` on PATH)
- The notebook has 3 webcam/GUI-dependent cells (indices 2, 6, 18) that must be skipped in a headless cloud environment.
- Non-webcam cells (data loading from `coords.csv`, model training, evaluation, pickle load/save) work fully.

### Testing without a webcam
Run the ML pipeline headlessly by loading `coords.csv`, training classifiers, and using MediaPipe in `static_image_mode=True` on images from `Train_Alphabet/`. The pre-trained model `asl.pkl` can also be loaded and used for inference on static images.

### No lint/test framework
This project has no linter configuration, test framework, or CI pipeline. Validation is done by running notebook cells or standalone Python scripts.
