<div align="center">

# ContactPrompt: Training-Free Dense Hand Contact Estimation with Multi-Modal Large Language Models

<b>[Daniel Sungho Jung](https://dqj5182.github.io/)</b>, <b>[Kyoung Mu Lee](https://cv.snu.ac.kr/index.php/~kmlee/)</b> 

<img src="asset/logo_cvlab.png" width="30%">

<b>Seoul National University</b>

<a>![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-brightgreen.svg)</a>
<a href="https://pytorch.org/get-started/locally/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white"></a>
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)
<a href='https://contactprompt-release.github.io/'><img src='https://img.shields.io/badge/Project_Page-ContactPrompt-green' alt='Project Page'></a>
<a href="https://arxiv.org/pdf/2605.05886"><img src='https://img.shields.io/badge/Paper-ContactPrompt-blue' alt='Paper PDF'></a>
<a href="https://arxiv.org/abs/2605.05886"><img src='https://img.shields.io/badge/arXiv-ContactPrompt-red' alt='Paper PDF'></a>


<h2>arXiv 2026</h2>

<img src="./asset/teaser.png" alt="Logo" width="75%">

</div>

_**ContactPrompt** is a **training-free** and **zero-shot** approach for **dense hand contact estimation** with **MLLMs** by bridging the **semantic reasoning** capability of MLLMs and **fine-grained** 3D hand geometry reasoning._



## Installation
* We recommend you to use an [Anaconda](https://www.anaconda.com/) virtual environment. Install PyTorch >=2.8.0 and Python >= 3.10.0. Our latest ContactPrompt model is tested on Python 3.10.19, PyTorch 2.8.0, CUDA 12.8.
* Setup the environment.
``` 
# Initialize conda environment
conda create -n contactprompt python=3.10 -y
conda activate contactprompt

# Install PyTorch
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128

# Install all remaining packages
pip install -r requirements.txt

# Separately install networkx (ignore error message)
pip install networkx==2.8.8
```


## Data
You need to follow our directory structure of the `data`.
* For evaluation: See [`docs/data_eval.md`](docs/data_eval.md).


## Running ContactPrompt
### Test
To evaluate ContactPrompt, please run:
```
python test.py --test_name {DATASET_NAME} --agent_model {AGENT_MODEL}
```

For example,
```
# GPT-5.5
python test.py --test_name MOW --agent_model gpt-5.5

# GPT-5.4
python test.py --test_name MOW --agent_model gpt-5.4

# Claude Opus 4.7
python test.py --test_name MOW --agent_model claude-opus-4.7

# Claude Sonnet 4.6
python test.py --test_name MOW --agent_model claude-sonnet-4.6
```

For the model output reported in our paper, please refer to [huggingface dataset](https://huggingface.co/datasets/dqj5182/contactprompt-output).

## Technical Q&A
* `ImportError: cannot import name 'bool' from 'numpy'`: Please just comment out the line `from numpy import bool, int, float, complex, object, unicode, str, nan, inf`.


## Acknowledgement
We thank:
* [3DAxisPormpt](https://www.sciencedirect.com/science/article/pii/S0925231225007441) for the inspiration of fine-grained reasoning with MLLMs.
* [HACO](https://arxiv.org/abs/2505.11152) for dense hand contact estimation framework.


## Reference
```  
@article{jung2026contactprompt,    
    title = {Training-Free Dense Hand Contact Estimation with Multi-Modal Large Language Models},
    author = {Jung, Daniel Sungho and Lee, Kyoung Mu},
    journal = {arXiv preprint arXiv:2605.05886},  
    year = {2026}  
}  
```