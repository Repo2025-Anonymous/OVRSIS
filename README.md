<div align="center">

# From Prompts to Manifolds

**LLM-Empowered Open-Vocabulary Remote Sensing Image Segmentation**

Ranwan Wu<sup>1</sup> · Xiangbo Shu<sup>1</sup> · Fang Zhao<sup>2</sup> · Guo-Sen Xie<sup>1,\*</sup>

<sup>1</sup> Nanjing University of Science and Technology &nbsp; &nbsp; <sup>2</sup> Nanjing University<br>
<sup>\*</sup> Corresponding author

[**Paper (PDF)**](TCSVT2026_OVRSIS.pdf) &nbsp; · &nbsp; [**Results**](#results) &nbsp; · &nbsp; [**Installation**](#installation) &nbsp; · &nbsp; [**Datasets**](#datasets) &nbsp; · &nbsp; [**Encoders**](#pretrained-encoders) &nbsp; · &nbsp; [**Training**](#training) &nbsp; · &nbsp; [**Evaluation**](#evaluation) &nbsp; · &nbsp; [**Citation**](#citation)

</div>

In an aerial image, a car and a storage tank can look alike when they occupy just a few pixels. A category name alone gives the model little guidance about which visual cues distinguish them. We describe each class in several ways and let the image determine which descriptions matter at each location.

![The framework encodes class descriptions with CLIP, combines the resulting anchors at each pixel, and decodes masks using CLIP and RS-DINO features.](assets/ovrsis_framework.png)

## Method

In open-vocabulary remote sensing image segmentation (OVRSIS), the model assigns each pixel a label from a user-supplied vocabulary. That vocabulary can include categories unseen during training.

1. **Semantic Prompt Enrichment (SPE).** An LLM writes eight short descriptions per class. For an airplane, one caption might describe the outline of the wings and another the shadow on the apron. The CLIP text encoder turns each description into a semantic anchor.
2. **Continuous Manifold Construction (CMC).** For each class, the model ranks anchors by their average similarity across the image and keeps the top five. A softmax over those anchors gives each pixel its own weighted combination of text embeddings.
3. **Manifold-driven visual decoding.** The decoder combines the text–image similarity maps from CLIP and RS-DINO. Two decoding blocks refine spatial detail and relationships between classes before the segmentation head predicts the mask.

The LLM runs **offline**. Training and inference read descriptions from JSON files and require no LLM API calls.

<details>
<summary><b>How does CMC change the activation maps?</b></summary>

<p align="center">
  <img src="assets/ovrsis_activations.png" width="640" alt="Activation maps for ships, water, trees, buildings and grass. Each scene compares CMC on the top row with a single prompt below.">
</p>

In each pair, the upper row uses CMC and the lower row uses a single prompt. Warmer colors indicate higher similarity. Compare the ship outlines in the first scene and the building footprint in the second (Figure 9).

</details>

## Results

With **ViT-L/14** trained on **DLRSD**, our method reaches **50.13% mean mIoU** across eight datasets, compared with **46.21%** for RSKT-Seg under the same protocol.

The column headers give the training dataset and CLIP backbone. Each cell shows **mIoU / mACC (%)** from [Table I of the paper](TCSVT2026_OVRSIS.pdf#page=6). The last row gives the reported means across all eight datasets, including the training domain.

| Evaluation dataset | DLRSD · ViT-B | DLRSD · ViT-L | iSAID · ViT-B | iSAID · ViT-L |
|:--|--:|--:|--:|--:|
| DLRSD | 83.72 / 90.83 | 85.92 / 92.08 | 27.23 / 61.70 | 33.10 / 68.13 |
| iSAID | 41.09 / 60.73 | 56.00 / 76.20 | 90.64 / 94.99 | 93.33 / 96.70 |
| LoveDA | 35.32 / 60.22 | 32.21 / 55.89 | 26.57 / 40.40 | 31.95 / 51.95 |
| Potsdam | 39.78 / 55.59 | 47.05 / 62.65 | 29.73 / 55.98 | 36.87 / 63.22 |
| UAVid | 31.24 / 47.83 | 29.09 / 48.90 | 20.71 / 39.54 | 23.43 / 50.79 |
| UDD5 | 48.28 / 68.98 | 53.32 / 72.09 | 36.19 / 62.80 | 38.94 / 65.21 |
| Vaihingen | 42.23 / 59.80 | 50.48 / 68.00 | 26.92 / 55.18 | 34.50 / 66.67 |
| VDD | 41.97 / 63.69 | 46.92 / 67.04 | 35.32 / 58.84 | 35.54 / 59.25 |
| **Mean** | **45.45 / 63.45** | **50.13 / 67.85** | **36.66 / 58.67** | **40.95 / 65.24** |

![Image, ground truth and segmentation prediction for each of the eight benchmarks.](assets/ovrsis_predictions.png)

*Figure 3. Predictions from ViT-L/14 trained on DLRSD. Each triplet shows the input image, ground truth and prediction from left to right.*

<details>
<summary><b>Component ablation on three transfer datasets</b></summary>

Table II reports mIoU (%) for ViT-L/14 trained on DLRSD.

| Components | UAVid | UDD5 | Vaihingen |
|:--|--:|--:|--:|
| Baseline | 23.53 | 43.62 | 43.21 |
| Baseline + SPE | 27.64 | 51.66 | 46.58 |
| Baseline + SPE + CMC | **29.09** | **53.32** | **50.48** |

</details>

## Installation

You will need the [datasets](#datasets), [class descriptions](#class-descriptions) and [encoder weights](#pretrained-encoders). The original description files and trained segmentation checkpoints are not included. The examples below show how to prepare your own.

Run the commands from the repository root on Linux with an NVIDIA GPU. The example uses the [RSKT-Seg](https://github.com/LiBingyu01/RSKT-Seg) environment and builds the bundled [Detectron2](detectron2/INSTALL.md). Use a CUDA toolkit compatible with your PyTorch build.

```bash
conda create -n ovrsis python=3.8 -y
conda activate ovrsis
conda install pytorch=2.3.0 torchvision=0.18.0 pytorch-cuda=11.8 -c pytorch -c nvidia -y
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation -e ./detectron2
python train_net.py --help
```

## Datasets

Download the preprocessed OVRSISBench data from the [RSKT-Seg project](https://github.com/LiBingyu01/RSKT-Seg#download-datasets) via [Baidu Netdisk](https://pan.baidu.com/s/1eXPwAbXRIecuy0-ZR6u0-Q?pwd=USTC) (code `USTC`) or the [Hugging Face evaluation archives](https://huggingface.co/datasets/kkk2026/OVRSISBenchtest/tree/main). Training also requires the source dataset's train and validation splits.

**Set the data root once.** Place the extracted folders under [`datasets/`](datasets/). In each relevant [`register_<dataset>.py`](RSKT_Seg/data/datasets/) file, change the `root` assignment at the bottom to `root = "datasets"`. These eight registrations use a fixed path and ignore `DETECTRON2_DATASETS`.

For training and validation, use the layout below. The braces stand for separate directories.

```text
datasets/
├── DLRSD_split/{train,val}/{imgs,D2masks}/
└── iSAID_split/{train,val}/{images,D2masks}/
```

<details>
<summary><b>Full evaluation directories and inference settings</b></summary>

Paths are relative to `datasets/`. Keep the filename extensions and capitalization shown below. Masks use PNG format. The sliding-window settings follow [`eval.sh`](eval.sh).

| Target | Images | Masks | Sliding window |
|:--|:--|:--|:--:|
| DLRSD | `DLRSD/imgs/*.jpg` | `DLRSD/D2masks` | Off |
| iSAID | `iSAID/imgs/*.png` | `iSAID/D2masks` | Off |
| LoveDA | `LoveDA/images_png/*.png` | `LoveDA/masks_png` | On |
| Potsdam | `Potsdam/imgs/*.png` | `Potsdam/D2masks` | Off |
| UAVid | `uavid/Images/*.png` | `uavid/Labels` | On |
| UDD5 | `UDD5/all/src/*.JPG` | `UDD5/all/gt` | On |
| Vaihingen | `Vaihingen/imgs/*.png` | `Vaihingen/D2masks` | On |
| VDD | `VDD/src/*.JPG` | `VDD/gt` | On |

</details>

## Class descriptions

Start from the ordered class lists in `datasets/`, such as [`DLRSD.json`](datasets/DLRSD.json). Follow the [prompt in the paper](TCSVT2026_OVRSIS.pdf#page=4) and save one file per dataset under `datasets/descriptions/`, keeping the same filename. The paper uses Gemini 3.1 to generate the descriptions.

Use each class name **exactly as written** in the class list. Give it **eight strings**, each fitting CLIP's 77-token limit including special tokens. Describe observable shape, color, texture, shadows and surroundings from above.

<details>
<summary><b>Example JSON entry for the DLRSD class <code>airplane</code></b></summary>

```json
{
  "airplane": [
    "Two swept wings extend from a long, narrow fuselage.",
    "A small horizontal tail crosses the rear of the aircraft.",
    "The bright body stands out against a gray concrete apron.",
    "An aircraft-shaped shadow falls beside the plane.",
    "From above, the wings and fuselage form a cross.",
    "Several aircraft sit nose-in along the edge of a terminal.",
    "A parked plane lies between painted lines near a boarding bridge.",
    "A white jet appears beside a taxiway, with dark engines under its wings."
  ]
}
```

Repeat for every class in the vocabulary. The captions above illustrate the file format.

</details>

> [!IMPORTANT]
> The [predictor](RSKT_Seg/modeling/transformer/RSKT_Seg_Predictor.py) substitutes template prompts for missing files or class keys. A matching key with the wrong number of captions raises an assertion. The commands below override all three JSON paths because some YAML files point to a different dataset or to 16-caption files.

## Pretrained encoders

Place **one CLIP checkpoint** and **RS-DINO** in `pretrain/`. The [CLIP loader](RSKT_Seg/third_party/clip.py) reads local files. The four configurations below disable RemoteCLIP.

| Encoder | Download | Local file |
|:--|:--|:--|
| CLIP ViT-B/16 | [OpenAI](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) | `pretrain/ViT-B-16.pt` |
| CLIP ViT-L/14@336px | [OpenAI](https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt) | `pretrain/ViT-L-14-336px.pt` |
| RS-DINO | [DINO weights linked by RSKT-Seg](https://github.com/LiBingyu01/RSKT-Seg#prepare-dino-vit-encoder-pretrained-file) | `pretrain/RSIB.pth` |

These weights initialize the encoders. For evaluation and visualization, use a segmentation checkpoint trained with the same backbone and source dataset as your configuration.

## Training

| Training dataset | ViT-B/16 | ViT-L/14@336px |
|:--|:--|:--|
| DLRSD | [vitb_384_DLRSD.yaml](configs/vitb_384_DLRSD.yaml) | [vitl_336_DLRSD.yaml](configs/vitl_336_DLRSD.yaml) |
| iSAID | [vitb_384_iSAID.yaml](configs/vitb_384_iSAID.yaml) | [vitl_336_iSAID.yaml](configs/vitl_336_iSAID.yaml) |

The paper uses four RTX 4090 GPUs, a total batch size of 16, and 10,000 AdamW steps. The example below sets the paper's learning rate and weight decay explicitly. The [training code](RSKT_Seg/RSKT_Seg.py) applies binary cross-entropy with logits to one-hot targets.

> [!NOTE]
> The paper uses **τ = 10**. The current [decoder](RSKT_Seg/modeling/transformer/RSKT_Decoder.py) defaults to `temperature=20.0` in `text_continuous_manifolds`. To use the paper's value, change that default to `10.0` for both training and inference. The current top-K value is already 5.

Set the source dataset and backbone once in Bash. Keep these variables in the same shell for evaluation and visualization.

```bash
SOURCE=DLRSD          # DLRSD or iSAID
BACKBONE=vitl_336     # vitb_384 or vitl_336
CONFIG="configs/${BACKBONE}_${SOURCE}.yaml"
OUT="output/${BACKBONE}_${SOURCE}"
CKPT="$OUT/model_final.pth"
```

```bash
python train_net.py --config-file "$CONFIG" --num-gpus 4 --dist-url auto \
  OUTPUT_DIR "$OUT" SEED 42 \
  MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON "datasets/$SOURCE.json" \
  MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON "datasets/$SOURCE.json" \
  MODEL.SEM_SEG_HEAD.LLM_DES_CLASS_JSON "datasets/descriptions/$SOURCE.json" \
  SOLVER.IMS_PER_BATCH 16 SOLVER.MAX_ITER 10000 \
  SOLVER.BASE_LR 0.0002 SOLVER.WEIGHT_DECAY 0.00001
```

## Evaluation

Set `CKPT` to the segmentation checkpoint you want to evaluate. The loop uses the full `*_all_sem_seg` registrations from [`eval.sh`](eval.sh). It switches the vocabulary, descriptions and inference settings together for each target. For a single dataset, keep only its name in the loop.

```bash
for target in DLRSD iSAID LoveDA Potsdam uavid UDD5 Vaihingen VDD; do
  case "$target" in
    DLRSD|iSAID|Potsdam) slide=False ;;
    *) slide=True ;;
  esac
  python train_net.py --config-file "$CONFIG" --num-gpus 1 --eval-only \
    OUTPUT_DIR "$OUT/eval-$target" MODEL.WEIGHTS "$CKPT" \
    MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON "datasets/$SOURCE.json" \
    MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON "datasets/$target.json" \
    MODEL.SEM_SEG_HEAD.LLM_DES_CLASS_JSON "datasets/descriptions/$target.json" \
    DATASETS.TEST "('${target}_all_sem_seg',)" \
    TEST.SLIDING_WINDOW "$slide" MODEL.SEM_SEG_HEAD.POOLING_SIZES '[1,1]'
done
```

For held-out validation on the training dataset, use `DLRSD_val_sem_seg` or `iSAID_val_sem_seg`. The full-dataset registrations can include training images. The original [`eval.sh`](eval.sh) also contains machine-specific paths and selects `model_0004999.pth` by default.

## Visualization

To overlay DLRSD labels on an image, replace `path/to/image.jpg` with your input path. The [demo](demo/demo.py) saves the overlay to `prediction.png`.

```bash
python demo/demo.py --config-file "$CONFIG" \
  --input path/to/image.jpg --output prediction.png --opts \
  MODEL.WEIGHTS "$CKPT" DATASETS.TEST "('DLRSD_all_sem_seg',)" \
  MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON "datasets/$SOURCE.json" \
  MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON datasets/DLRSD.json \
  MODEL.SEM_SEG_HEAD.LLM_DES_CLASS_JSON datasets/descriptions/DLRSD.json \
  TEST.SLIDING_WINDOW False MODEL.SEM_SEG_HEAD.POOLING_SIZES '[1,1]'
```

## Citation

If you use this work, please cite the manuscript.

```bibtex
@unpublished{wu2026prompts,
  title  = {From Prompts to Manifolds: {LLM}-Empowered Open-Vocabulary Remote Sensing Image Segmentation},
  author = {Wu, Ranwan and Shu, Xiangbo and Zhao, Fang and Xie, Guo-Sen},
  year   = {2026},
  note   = {Manuscript}
}
```

## Acknowledgments

Our implementation builds on [RSKT-Seg](https://github.com/LiBingyu01/RSKT-Seg), [CAT-Seg](https://github.com/cvlab-kaist/CAT-Seg), [Detectron2](https://github.com/facebookresearch/detectron2) and [CLIP](https://github.com/openai/CLIP). We thank the RSKT-Seg authors for preparing OVRSISBench and the dataset creators for sharing their imagery and annotations.
