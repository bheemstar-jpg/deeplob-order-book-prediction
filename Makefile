.DEFAULT_GOAL := smoke

PY ?= python
DEVICE ?= auto
H ?= 10
SEED ?= 42
EPOCHS ?= 8
ARCHIVES ?= data/bybit
MODELS := majority logreg mlp lstm_only cnn_only deeplob
RUN := $(PY) -m src.train --device $(DEVICE) --epochs $(EPOCHS) --seed $(SEED)

.PHONY: all test smoke fi2010 crypto prepare-crypto replay baselines deeplob ablation report video

test:
	$(PY) -m unittest discover -s tests -v

smoke:
	$(PY) -m src.synthetic
	$(PY) -m src.train --dataset smoke --model deeplob --device cpu --epochs 1 --out results/smoke

all: fi2010

fi2010:
	@set -e; for model in $(MODELS); do $(RUN) --dataset fi2010 --model "$$model" --horizon $(H); done

prepare-crypto:
	$(PY) -m src.bybit "$(ARCHIVES)" data/crypto.npz

crypto:
	@set -e; for model in $(MODELS); do $(RUN) --dataset crypto --model "$$model" --train-stride 30 --eval-stride 20; done

replay:
	$(PY) -m src.costs data/crypto.npz results/crypto --seed $(SEED)

baselines:
	@set -e; for model in majority logreg mlp; do $(RUN) --model "$$model" --horizon $(H); done

deeplob:
	$(RUN) --model deeplob --horizon $(H)

ablation:
	@set -e; for model in lstm_only cnn_only; do $(RUN) --model "$$model" --horizon $(H); done

report:
	$(PY) -m src.report

video:
	$(PY) -m src.video
