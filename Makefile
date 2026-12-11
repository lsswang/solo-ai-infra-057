.PHONY: test acceptance stress naive sweep train install

install:
	pip install -e '.[test]'

test:
	python3 -m pytest -q

stress:
	python3 -m corevein.benchmark stress

naive:
	python3 -m corevein.benchmark naive

sweep:
	python3 -m corevein.benchmark sweep

train:
	python3 -m corevein.train --steps 500 --sections 12 --size 320

acceptance:
	bash scripts/run_acceptance.sh

full-test:
	COREVEIN_RUN_STRESS=1 python3 -m pytest -q
