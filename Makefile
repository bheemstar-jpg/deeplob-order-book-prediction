# Put the FI-2010 NoAuction DecPre files in data/ first (see README).
TRAIN=data/Train_Dst_NoAuction_DecPre_CF_7.txt
TEST=data/Test_Dst_NoAuction_DecPre_CF_7.txt data/Test_Dst_NoAuction_DecPre_CF_8.txt data/Test_Dst_NoAuction_DecPre_CF_9.txt
H?=10

smoke:
	python -m src.synthetic data/synthetic_train.txt
	python -m src.train --model deeplob --train data/synthetic_train.txt --test data/synthetic_train.txt --epochs 1 --out results/smoke

all: baselines deeplob ablation
baselines:
	python -m src.train --model logreg --train $(TRAIN) --test $(TEST) --horizon $(H)
	python -m src.train --model mlp --train $(TRAIN) --test $(TEST) --horizon $(H)
deeplob:
	python -m src.train --model deeplob --train $(TRAIN) --test $(TEST) --horizon $(H)
ablation:
	python -m src.train --model cnn_only --train $(TRAIN) --test $(TEST) --horizon $(H)
