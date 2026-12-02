# My Sample Projects

A collection of early programming and computer-vision exercises. The repository currently groups work into two areas.

## Projects

### Face recognition and attendance

The `Face_recognisation/` directory contains several iterations of webcam-based face detection and attendance experiments:

- **Face detection:** OpenCV Haar-cascade detection using `cv2.CascadeClassifier`.
- **Face recognition attendance:** Uses OpenCV and the `face_recognition` package to capture training photos, compare face encodings, and write attendance rows to dated CSV files.
- **Training and local data:** The attendance prototype stores training images and name/roll-number metadata in local folders and JSON files.

These are learning prototypes, not production identity or attendance systems. Face images and attendance records are sensitive personal data. Use only with informed consent, and do not rely on face matching as the sole basis for consequential decisions.

**Existing-data review:** Some sample face photos or attendance files may already be tracked in this repository. The `.gitignore` rules only prevent future untracked local data from being added; they do not remove existing tracked files or erase them from Git history. Review those files and remove or anonymize any real biometric images, names, roll numbers, or attendance records before keeping the repository public.

To run the final attendance experiment locally (from the project folder):

```bash
cd "Face_recognisation/final"
python -m pip install opencv-python face-recognition
python main.py
```

The application requires a working webcam and a compatible installation of the native dependencies used by `face_recognition`.

### Amazon-style storefront page clone

The `Web_clone/` directory contains a static storefront layout exercise built with HTML and CSS. It uses local image assets and Font Awesome from a CDN.

Open `Web_clone/amazon.html` in a browser to view the page. It is a front-end practice clone only; it is not affiliated with Amazon and does not implement shopping, payments, accounts, or a live product catalogue.

## Repository layout

```text
.
├── Face_recognisation/
│   ├── face detect only/
│   ├── face  recongition manual/
│   ├── final/
│   └── final - Copy/
└── Web_clone/
    ├── amazon.html
    ├── style.css
    └── local image assets
```

## Browser screenshot

The following capture was rendered from the repository's actual `Web_clone/amazon.html` page in Chromium. No biometric sample images or attendance records are used in the screenshot gallery.

![Amazon-style static storefront clone](docs/screenshots/01-amazon-style-storefront.png)

## Repository

[Browse the source code](https://github.com/gauravagarwa1/My-Sample-Projects)
