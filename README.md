# TopoKD

This is the source code of TopoKD, a semi-supervised domain-adaptive framework for road extraction from remote sensing imagery.

> **Note**: The paper is currently under review at ISPRS Journal of Photogrammetry and Remote Sensing. At present, we only provide the inference code and a representative pretrained model (DeepGlobe → Massachusetts, 20% labeled-target setting) for result verification. The complete source code and related details will be fully open-sourced once officially accepted.

## 🛠️ Environment Setup

We recommend using Anaconda or Miniconda to configure the environment. You can quickly set up the required dependencies using the provided `requirements.yml` file:

```Python
# Create the conda environment
conda env create -f requirements.yml

# Activate the environment
conda activate TopoKD
```


## 📦 Pre-trained Model

Please download the pre-trained model weights via the Baidu Netdisk link below and place them in the `checkpoints/` directory:

* **Link:** [Baidu Netdisk](https://pan.baidu.com/s/1dzfLjzg2EDCj91vOnZRuwQ?pwd=w64x)
* **Access Code:** `w64x`



## 🚀 Run Inference

After setting up and activating the environment, please run the following command to test the road extraction:

```Python
python inference.py \
    --config ./configs/train_config.json \
    --checkpoint ./weights/Deep_to_Massa_0.2_labeled_DLinkNet.pth \
    --input_dir ./test_data/Massachusetts/images/ \
    --output_dir ./test_data/Massachusetts/predictions/
```


## 📂 Repository Structure

The current repository structure and descriptions are as follows:

TopoKD/
├── models/                     # Model architecture definitions
│   └── DLinkNet/               # Base network and core model directory
│       ├── resnet.py           # Feature extraction backbone
│       ├── encoder_decoder.py  # Encoder-decoder structure definitions
│       ├── TopoKD.py           # Complete TopoKD model (module details will be fully released upon acceptance)
│       └── TopoKD_inference.py # TopoKD structure specifically for inference
├──test_data/                # Sample cross-domain images for reviewers to test
├── checkpoints/                    # Directory for pre-trained weights
├── inference.py                # Script for model inference and mask generation
├── requirements.yml            # Conda environment configuration
└── README.md                   # This readme file
