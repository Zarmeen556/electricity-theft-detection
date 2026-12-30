# Electricity Theft Detection Using Machine Learning

Finds electricity consumers whose monthly use looks like labelled theft cases, gives each a risk score from 0 to 100 with Low, Medium or High suspicion, and produces an inspection list.

## Start the dashboard

**Windows:** double-click `run_app.bat`. The first start installs the packages (a few minutes, needs internet); after that it opens straight away in your browser.

**Or from a terminal** (Python 3.11 or 3.12):

```
pip install -r requirements.txt
streamlit run app.py
```

It opens with the sample data loaded; to check other consumers, open **Use your own file**. The sample is 400 real consumers the model never trained on.

## Chat with a language model (optional)

The page **Ask a question** is a chat that answers any question, and the button **Explain in plain words** explains one consumer. Both use a language model on your own computer. No account or key is needed, and consumer data is not sent to the internet. To switch it on:

1. Install Ollama from https://ollama.com/download
2. In a terminal: `ollama pull llama3.2:3b` (about 2 GB, once)

At the top of the page you choose what to ask about:

- **Anything**: every topic, including the file and the project.
- **This project**: only the inside of the project, that is its files, code, settings, steps, results and the loaded consumers. The code shown is read from the project files. When the model explains a function in its own words, the page says that this is not checked.

How the answers are made:

- **General questions** go straight to the model, which remembers the conversation. These answers are not checked and can be wrong. The model has no internet, so it does not know today's news or prices.
- **Questions about the file or the project** are answered from facts the program selects. It removes sentences that contain other numbers, months or consumers, but the model can still word something badly, so check the facts under each answer.

The model never sets the risk score. Without a model, the page still gives the exact facts about the file and the project.

**Another model:** every chat model installed in Ollama appears in the list on the page. A larger one, for example `ollama pull qwen3:4b` or `ollama pull gemma3:4b`, usually answers better but is slower and needs more memory. `ETD_LLM` sets the one that is chosen first.

## Your own data

CSV or Excel, in either layout:

| Layout | Columns |
|---|---|
| Wide | `consumer_id`, then one column per month (`2024-01`, `2024-02`, ...) or per day |
| Long | `consumer_id`, `month`, `kwh` |

An optional `FLAG` column (1 = theft, 0 = normal) lets the app compare its scores with known cases. A consumer needs at least 6 months of data.

## Rebuild everything

```
python prepare_data.py     # download and clean the dataset (about 52 MB)
python train.py            # train and compare the six models
python make_figures.py     # draw the figures and the sample file
python -m pytest           # run the tests
```

`python train.py --tune` also repeats the search for model settings.

## What is in the folder

| Path | Contents |
|---|---|
| `app.py` | Streamlit dashboard |
| `etd/data.py` | Cleaning, daily-to-monthly conversion, reading uploaded files |
| `etd/features.py` | Feature extraction |
| `etd/models.py` | The six models, thresholds and metrics |
| `etd/risk.py`, `etd/report.py` | Risk score and levels; Excel report |
| `etd/assistant.py`, `docs/assistant_guide.md` | Question assistant and the project facts it uses |
| `etd/inside.py`, `docs/inside_the_project.md` | The option "This project": what it knows about the files and the code |
| `notebooks/` | The project step by step, with outputs |
| `results/` | All result tables and figures |
| `docs/` | Project report |

## Data

State Grid Corporation of China consumption data, released with Zheng, Yang, Niu, Dai and Zhou (2018), *Wide and Deep Convolutional Neural Networks for Electricity-Theft Detection to Secure Smart Grids*, IEEE Transactions on Industrial Informatics 14(4), 1606-1615. The authors ask users of the dataset to cite this paper. Source: https://github.com/henryRDlab/ElectricityTheftDetection

A high score is a reason to inspect a connection, not proof of theft.
