# This is the code for AAAI 2026 paper: Autonomous Concept Drift Threshold Determination


**To generate CIFAR10-CD dataset, run `cifar10_preprocess.ipynb`.**

**For experiments that our method DTD boosts classic drift detectors and SOTA method PUDD, run the following command:**

```bash
python main.py --ddm_name DDM --ensemble False --threshold -3 --dataset sea0 --continual True --classifier_name GNB
```

The option for ddm_name is DDM, EDDM, HDDM_W, HDDM_A, KSWIN, PH, PUDD.

The option for dataset is sea0, sea10, sea20, sine, mixed, elec2, powersupply, cifar10, airline.

The option for classifier_name is GNB, hoeffding, DNN, resnet18. Note resnet18 is only for cifar10.

The option for continual is True or False.

The option for threshold is -3, -1, -5. (To test the performance of DTD when threshold of PUDD is -3, -1, -5. Note that this threshold parameter is useless when boosting other detectors. The threshold for other detectors is as their default values.)



**For comparison with other SOTA methods, run the following command:**

```bash
python main.py --ddm_name PUDD --ensemble True --threshold -3 --dataset sea0 --continual True --classifier_name DNN
```

The option for dataset is sea0, sea10, sea20, sine, mixed, elec2, powersupply, cifar10, airline.

The option for classifier_name is GNB, hoeffding, DNN, resnet18. Note resnet18 is only for cifar10.

The option for threshold is -3, -1, -5. 


**For abaltion study of hyperparameter k, run the following command:**

```bash
python main.py --ddm_name DDM --ensemble False --threshold -3 --dataset sea0 --continual True --classifier_name GNB --evaluation_interval_n 3
```
The option for evaluation_interval_n is [1,10].

Other options are the same as above.


CUDA_VISIBLE_DEVICES=1 nohup python main.py --ddm_name PUDD --ensemble False --threshold -3 --dataset sea0 --continual True --classifier_name GNB > logs/PUDD_sea0_continual_GNB_t-3_cuda1.log  &


The experiment results will be saved in `results/result_adjusted.csv`.


python main.py --ddm_name DDM --ensemble False --threshold -3 --dataset sea0 --continual True --classifier_name GNB
