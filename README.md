# 🛰️ CubeSat 3U ADCS Simulation - Basilisk

Este repositório contém o processo de desenvolvimento de uma simulação do sistema de Determinação e Controle de Atitude (ADCS) para um **CubeSat 3U**, desenvolvida utilizando o framework **Basilisk** em ambiente **Google Colab**.

O projeto final simula a transição operacional da espaçonave em dois estágios principais de missão:
1. **Estágio 1 — Detumbling:** Atuação via Magnetorquers (**Hyperion HT-MTQ200**) utilizando a lei de controle **B-dot**.
2. **Estágio 2 — Apontamento grosso (Apontamento de corpo):** Atuação via 3x _Reaction Wheels_ (**Hyperion RW210**), com estimação de atitude via **_Unscented Kalman Filter_ (UKF)** integrando dados do  Giroscópio (**MPU-9250**) e _Star Tracker_ (**ST-200**).
3. **Estágio 2 — Apontamento fino (Apontamento óptico):** Atuação simulada pelo pat_block, simulando um FSM A7M20.2-2000AL da Mirrorcle, controle PID e quad-sensor.

---

## 📁 Estrutura do Repositório

```text
Basilisk - ADCS/
├── vizard/                  # Modelo .glb para visualização 3D no Vizard
├── references/              # Documentação técnica e artigos  
├── examples/                # Scripts de referência do próprio Basilisk
├── testes/                  # Testes graduais implementados no Colab
