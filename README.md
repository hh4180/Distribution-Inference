


## Usage
For dirichlet partition
```shell
cd data/utils
python run.py -d mnist -a 0.5 -cn 10
cd ../../

cd src/server
python fedavg.py -d mnist -a 0.5
```
And for iid partition use "-iid 1"

About methods of generating federated dastaset, go check [`data/README.md`](https://github.com/KarhouTam/FL-bench/tree/master/data/#readme) for full details.


### Monitor

1. Run `python -m visdom.server` on terminal.
2. Go check `localhost:8097` on your browser.








