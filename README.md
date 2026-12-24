Privacy-Preserving Federated Swarm Intelligence

Project Overview

Develop a decentralized Machine Learning framework that trains deep neural networks across simulated edge devices such as mobile phones and IoT sensors without transmitting raw data to a central server.

The system uses Fully Homomorphic Encryption (FHE) to securely aggregate model weights while preserving data privacy.

Project Objectives

- Simulate isolated edge devices using Docker Compose.
- Distribute a highly non-IID dataset across client nodes.
- Implement Federated Averaging (FedAvg).
- Integrate Fully Homomorphic Encryption using TenSEAL.
- Implement Differential Privacy.
- Develop Byzantine-fault-tolerant aggregation.
- Benchmark communication overhead and convergence time.
- Build an administrative dashboard.

Weekly Development Plan

Week 1: Federated Learning Setup

- Set up a virtualized edge-device network.
- Distribute a non-IID dataset.
- Implement baseline FedAvg.

Week 2: Homomorphic Encryption

- Integrate TenSEAL.
- Encrypt model weights.
- Implement encrypted weight aggregation.
- Establish CI/CD pipelines.

Week 3: Privacy and Security

- Implement gradient quantization and sparsification.
- Introduce Differential Privacy.
- Develop Byzantine-fault-tolerant aggregation.

Week 4: Benchmarking and Dashboard

- Benchmark communication overhead and convergence time.
- Develop an administrative dashboard.
- Document cryptographic security guarantees.

Technologies Used

- Python
- PyTorch
- Docker Compose
- TenSEAL
- Opacus
- Git and GitHub
- CI/CD Pipelines

Team Members

Nitin kumar,navya,jhansi

Project Status

Currently in development.
