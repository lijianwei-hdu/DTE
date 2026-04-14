# Decoupling Time Scales and Environments in Equivariant Graph Neural Networks for Spatio-Temporal Dynamics


![Overview](DTE.png "Overview")

![Overview](C:\Users\0\Desktop\new_paper\Fig1.png)


## Initialize Environment
It is suggested to use `conda` to manage the python environment, and you can install the required packages from the provided `environment.yml` directly.
```python
conda env create --file environment.yml
```


## Data Preparation
We provide three datasets in [Google Drive](https://drive.google.com/drive/folders/1CN7HSH4Wz0dLekWDuOZKVyPSoK7-6Bxa?usp=drive_link)


**1. MD17**

The MD17 dataset can be downloaded from [MD17](http://quantum-machine.org/gdml/#datasets). 

**2. MD22**

The MD22 dataset can be downloaded from [MD22](http://www.sgdml.org/). The splits are provided in the MD22 folder.


## Training and Evaluation

**1. MD17**

```bash
python main_md17.py 
```

**2. MD 22**

```bash
python main_md22.py
```



