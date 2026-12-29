PYTHON ?= python3

.PHONY: all native test test-python clean
all: native h3_nodes/h3-face-points

native:
	$(MAKE) -C engine h3 libh3latent.dylib

h3_nodes/h3-face-points: h3_nodes/FacePoints.swift
	xcrun swiftc -O $< -o $@

test: all
	$(MAKE) -C engine test test-singularity test-attention

test-python: all
	"$(PYTHON)" -B -m unittest discover -s tests

clean:
	$(MAKE) -C engine clean
	rm -f h3_nodes/h3-face-points
