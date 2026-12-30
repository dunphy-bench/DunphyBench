"""MeMento: preference-conditioned multimodal memory for DunphyBench agents (paper, Section 5).

For every house the agent leaves, MeMento keeps one evidence-state token per requirement in the input space of the frozen
VLM policy, built in three stages:
  select     selector.py, train_selector.py (+ train_selector_qa.py)   preference-conditioned key-frame selection
  integrate  integrate.py                                              two-pass reading of a house by the frozen VLM
  organize   adapter.py, train_adapter.py, oracle.py                   evidence-state adapter, trained on simulator targets
  inject     memento_service.py, memory_prompts.py                     memory service read by src/evaluation/agents/memento_agent.py

Shared pieces: config, backbones / backbone (frozen backbone access), data (sessions, instances, house features),
sim_labels (step relevance from simulator truth), qa, encoders and build_features (step-token caches), prompts.
baselines/ holds the memories and ablations the paper compares against; probe.py is the memory probe.
"""
