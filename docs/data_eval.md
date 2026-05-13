## Data
You need to follow directory structure of the `data` as below.
```
${ROOT} 
|-- data  
|   |-- base_data
|   |-- MOW
|   |   |-- data
|   |   |-- preprocessed_data
|   |   |-- splits
|   |   |-- dataset.py
```

* Download `base_data` by running:
```
bash scripts/download_base_data.sh
```

#### MOW dataset
```
${ROOT} 
|-- data
|   |-- MOW
|   |   |-- data
|   |   |   |-- images
|   |   |   |-- masks
|   |   |   |-- poses.json
|   |   |-- preprocessed_data
|   |   |   |-- test
|   |   |   |   |-- contact_data
|   |   |-- splits
|   |   |   |-- test.json
|   |   |-- dataset.py
```
* Download `images`, `poses.json` by running:
```
bash scripts/download_official_mow.sh
```

* Download `masks`, `preprocessed_data`, `splits` by running:
```
bash scripts/download_preprocessed_mow_data.sh
```