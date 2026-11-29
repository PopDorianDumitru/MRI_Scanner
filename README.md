# MRI Scanner

**A browser-based tool for classifying brain MRI scans and generating synthetic MRI slices.**

Upload a 3D scan or a single slice and see the model's predicted dementia severity class alongside an image preview. Switch to the generator to create synthetic examples for a selected class. Both workflows run through one web app, so you can try the models without opening a notebook or writing inference code.

| Classify an MRI | Generate synthetic slices |
| --- | --- |
| <img src="docs/readme/mri-classifier.png" width="420" alt="Classifier showing a Normal prediction and the axial slice extracted from the bundled sample scan"> | <img src="docs/readme/mri-generator.png" width="420" alt="Generator showing five synthetic MRI slices for the selected Severe Dementia class"> |
| A sample `.nii.gz` scan, its center slice, and the model's predicted class. | Five synthetic slices from one class-conditioned generation request. |

## What you can do

- **Inspect a model prediction.** Upload a NIfTI volume (`.nii.gz`) or a PNG/JPEG slice. The app displays the predicted class beside the preview so you can see which scan or slice produced the result.
- **Create examples on demand.** Choose one of five classes and generate up to five synthetic slices in one request. Use the outputs to demonstrate the workflow or explore generated examples across classes without uploading a scan.

This prototype is for demonstration and experimentation. Clinical use requires validation.

## How it works

The React and Vite frontend sends multipart requests to a FastAPI backend. The API exposes two model workflows.

```mermaid
flowchart LR
    UI["React web app"] --> API["FastAPI"]
    API --> CNN["NIfTI / image preprocessing + PyTorch CNN"]
    API --> GAN["Class-conditioned R3GAN"]
    CNN --> Result["Predicted class and image preview"]
    GAN --> Gallery["Synthetic PNG gallery"]
```

| Endpoint | Inference path |
| --- | --- |
| `POST /classify/` | NiBabel reads the volume and extracts the center slice in the requested plane. The browser defaults to axial. The API also accepts coronal and sagittal. |
| `POST /classify/image` | A PNG or JPEG goes through grayscale conversion, resizing to 128 × 128, and normalization before inference. Both classify endpoints use the same five-class PyTorch CNN and return a label plus a base64-encoded PNG preview. |
| `POST /generate/` | The requested class is encoded as a one-hot vector and paired with a different latent sample per image. The R3GAN generator returns grayscale outputs, which the API encodes as PNGs for the browser gallery. |

The [backend test suite](app/backend/tests) covers request validation, preprocessing, and API responses. Integration tests exercise the route-to-service path with mocked model outputs.

## How I trained the models

### Generating MRI slices with R3GAN

A generative adversarial network (GAN) trains two networks together. The **generator** takes random noise and a severity label and produces a synthetic MRI slice. The **discriminator** scores a real slice and a generated slice from the same class. R3GAN learns from the difference between those scores and uses gradient penalties on both real and generated inputs to stabilize training. In the app, the generator runs on its own, so the same label can produce different slices from different random inputs. [R3GAN paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/4e2acb1e1c8e297d394ae29ed9535172-Abstract-Conference.html)

```mermaid
flowchart LR
    Z["Random noise"] --> G["Generator"]
    Y["Severity label"] --> G
    G --> S["Synthetic MRI slice"]
    S --> D["Discriminator compares scores"]
    R["Real MRI slice from the same class"] --> D
    Y --> D
    D -. Training feedback .-> G
    S --> UI["App preview or classifier training data"]
```

I matched T1-weighted scans from OASIS-3 to each participant's nearest Clinical Dementia Rating (CDR) assessment, then extracted and resized central axial slices to 128 × 128. For the conditional generator, I used a dataset of 10,325 labeled slices across five severity classes. I trained on one Colab A100 with a batch size of 24. The saved run logged roughly 94,000 image presentations, including repeat passes through the dataset. [OASIS-3 dataset paper](https://doi.org/10.1101/2019.12.13.19014902) · [Training configuration](models/model_alpha/training_options.json) · [Training log](models/model_alpha/stats.jsonl)

### Testing synthetic data with a separate classifier

I trained a five-class 2D CNN with three convolutional blocks, using Adam and cross-entropy. I compared training on real slices alone, a 4:1 mix of real and GAN-generated slices, and synthetic slices alone. All three variants were evaluated on real MRI slices.

The real-only and 4:1 runs both reached **73% overall accuracy** on the slice-level test set. With the 4:1 mix, recall for the Severe class rose from **48% to 73%**, while recall for the Moderate class fell from **70% to 47%**. The split was stratified by class at the slice level. A patient-level evaluation would be needed to measure how well the classifier generalizes to new patients. [CNN architecture](R3GAN/MRI2DCNN.py)

## Run locally

You’ll need Docker with Compose, Node.js 20+, and the project’s two trained checkpoints. The public repository contains the application and a bundled example scan. The checkpoints are stored separately and must be available before the API starts.

Place trusted copies of the checkpoints at these paths, which match the defaults in [Docker Compose](docker-compose.yml).

```text
app/backend/models/
├── CLASSIFIER_ALPHA.pkl
└── R3GAN_ALPHA.pkl
```

Start the API from the repository root.

```bash
docker compose up --build -d
```

Set `VITE_API_URL=http://localhost:8000` in `app/ui/.env.local`, then start the frontend.

```bash
cd app/ui
npm ci
npm run dev
```

Open the Vite URL printed in the terminal. Use the [bundled NIfTI scan](app/ui/src/assets/sub-OAS31114_sess-d4375_T1w.nii.gz) to try classification. FastAPI’s interactive API docs are at [localhost:8000/docs](http://localhost:8000/docs).

## Code and credits

- [React UI](app/ui/src/pages) contains the upload, prediction, and generation screens.
- [FastAPI routes](app/backend/api) and [model services](app/backend/services) handle requests, input processing, and inference.
- [R3GAN](R3GAN/README.md) contains the upstream generator implementation and its documentation. [Synthetic GAN Generated Data](https://github.com/PopDorianDumitru/Synthetic_GAN_Generated_Data) is the companion project covering the training-data experiment.
