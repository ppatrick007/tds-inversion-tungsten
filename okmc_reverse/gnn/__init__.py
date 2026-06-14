# okmc_reverse/gnn/__init__.py
"""Graph-neural-network surrogate of the DFT-calibrated H-binding oracle.

The GNN learns the oracle's de-trapping-energy spectrum from cluster *geometry* over thousands of
sampled clusters, with a 1-D geometry bottleneck that later distills into the dimensionless
descriptor τ. `data` builds the training dataset (graphs + real-oracle labels) directly from the
calibrated oracle in artifacts/p7_oracle_calibration.npz.
"""
