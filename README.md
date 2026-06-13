# 🌧️ Sistema de Priorização de Áreas de Risco — Juiz de Fora/MG

Projeto desenvolvido para a disciplina de **Data Science** na **UniNassau**, com o objetivo de identificar e priorizar bairros vulneráveis a eventos de chuvas intensas em Juiz de Fora/MG.

---

## 📌 Sobre o Projeto

O sistema integra dados de precipitação em tempo real do **INMET** (Instituto Nacional de Meteorologia) com variáveis estruturais dos bairros (densidade populacional, infraestrutura e altitude), gerando um **Índice de Risco** que orienta ações de prevenção e resposta a emergências.

---

## ⚙️ Metodologia

O índice é calculado em duas etapas:

**1. Score de vulnerabilidade estrutural do bairro (0–10)**
```
score = w1 × densidade_norm + w2 × risco_infra + w3 × risco_altitude
```

**2. Multiplicador logarítmico de chuva**
```
fator_chuva = log(1 + precipitação) / log(1 + 50mm_referência)
índice_final = score × fator_chuva  [cap: 10]
```

O uso do **logaritmo** garante que eventos extremos amplificam o risco sem eliminar as diferenças entre bairros — problema comum em modelos lineares.

### Classificação
| Índice | Nível |
|--------|-------|
| ≥ 7    | 🔴 CRÍTICO  |
| ≥ 4    | 🟡 ALTO     |
| ≥ 2    | 🟠 MODERADO |
| < 2    | 🟢 BAIXO    |

---

## 🗂️ Fontes de Dados

| Dado | Fonte |
|------|-------|
| Precipitação em tempo real | API REST do INMET (estação A518 — JF) |
| Fallback histórico | Dados reais de fev/2026 — JF (354mm em 14 dias) |
| Densidade populacional | IBGE / estimativas de campo |
| Infraestrutura e altitude | Avaliação técnica por bairro |

---

## 🚀 Como Rodar Localmente

```bash
# 1. Clone o repositório
git clone https://github.com/seu-usuario/seu-repo.git
cd seu-repo

# 2. Instale as dependências
pip install -r requirements.txt

# 3. Rode o app
streamlit run "Projeto - previsão de risco de chuva.py"
```

---

## 🛠️ Tecnologias

- **Python 3.12**
- **Streamlit** — interface interativa
- **Pandas / NumPy** — processamento de dados
- **Matplotlib / Seaborn** — visualizações
- **API INMET** — dados meteorológicos em tempo real

---

## 👤 Autor

**Felipe Roque Gomes**  
Curso de Data Science — UniNassau  
Juiz de Fora, MG — 2026
