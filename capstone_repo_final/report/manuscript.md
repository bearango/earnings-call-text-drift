## Abstract

When a company reports its quarterly results, managers also hold a conference call. This paper asks a simple question: do the words used in that call help predict how the stock moves in the next three months, and could an investor make money from it after paying trading costs? We study 29,228 calls of 576 large US companies from 2006 to 2025. We measure the tone of each call with a finance word list (Loughran-McDonald) and with an AI language model (FinBERT), and we test the predictions only on years the models have never seen (2012-2025). Tone is clearly linked to the price move on the day of the call, so the market reads the words quickly. For the next 60 trading days, the models do not predict better than a guess of zero. A more flexible model (LightGBM) finds a small signal in the text (rank correlation 0.024 against 0.004 without text), but it is weak and appears in only one of three comparisons. A long-short strategy built on it earns a Sharpe ratio of 0.13 before costs and -0.01 after costs of 0.10% per trade. We recommend not using the signal.

## 1. Introduction and business problem

**The situation.** Four times a year, listed companies publish their results. On the same day, managers hold a conference call. They explain the numbers and answer questions from analysts. Investors read the numbers, but they also listen to how managers speak: confident, careful, worried.

**The puzzle.** Stock prices often keep moving in the same direction for weeks after good or bad news. This is called post-earnings-announcement drift, or PEAD. If it exists, an investor could buy after good news and sell after bad news. Recent research finds that the old version of this drift, based on the profit number, has almost disappeared, but that a drift based on the words of the call is larger. [Meursault et al.](https://www.philadelphiafed.org/-/media/FRBP/Assets/working-papers/2021/wp21-07.pdf) find this for 2010-2019. Other studies find that the tone of news predicts short-term price moves ([Tetlock, 2007](https://papers.ssrn.com/abstract=685145)), that machine learning on announcements can earn a good return after costs ([Schnaubelt and Seifert](https://www.iwf.rw.fau.de/files/2020/04/04_2020.pdf)), and that language models can read press releases and headlines usefully ([Wu et al., 2025](https://arxiv.org/pdf/2509.24254v2); [Lopez-Lira and Tang](https://arxiv.org/abs/2304.07619)).

**The business question.** An asset manager or a risk team would ask: when the call ends, is its content already in the price, or does the market take time to absorb it, so that someone can trade on it? We test this on large US companies.

**What we do, in plain words.** For every call we do three things. First, we measure the tone of the words. Second, we use that tone to predict the stock's return over the following 60 trading days. Third, we check whether a simple long-short strategy based on those predictions would have made money after trading costs. A long-short strategy buys the stocks predicted to do best and sells short the stocks predicted to do worst.

**What we measure.** We do not use the raw stock return, because most stocks move with the market. We use the *abnormal return*: the stock's return minus the return we would expect from the market and from a few well-known risk factors (size, value, profitability, investment and momentum). It shows how much the stock moved because of company-specific news.

**Why 60 trading days.** Sixty trading days is about three months, which is roughly the time until the next quarterly report (about 63 trading days). Studies of PEAD usually look at drift over about one quarter, because after the next report the new news takes over. We chose 60 days before looking at any result and did not try other values, so we did not pick the window that looks best.

**What we call "words".** We use two tools to turn text into a number:

- *The Loughran-McDonald dictionary.* This is a list of words written by two finance professors, Tim Loughran and Bill McDonald (University of Notre Dame). They built it from company reports. Each word is marked as negative, positive or uncertain. Everyday dictionaries get finance wrong: "tax", "cost" or "liability" are normal words in finance, not bad news. We count the share of positive and negative words in a call, and define tone as (positive minus negative) divided by (positive plus negative). A high tone means a positive call.
- *FinBERT.* This is an AI language model that was trained on general text and then on financial text. It reads one sentence at a time and says how likely it is that the sentence is positive, negative or neutral. We score a sample of sentences from each call and take the average of "positive minus negative".

**Hypotheses.** H1: the tone of the call is linked to the stock move on the day of the call, so the market reads the words at once. H2: the tone also predicts the move after that day. H3: if there is any value, it is in more flexible models, in smaller stocks and in earlier years.

**Why AI, and what it must beat.** AI is only useful if it beats simpler methods. So we compare a ladder of models. L0 predicts zero. L1 uses only the stock move on the call day plus a few risk measures. L2 adds the dictionary tone. L3 adds FinBERT. L4 uses more flexible models (elastic net and LightGBM), each with and without the text, so we can see exactly what the text adds.

**How we judge success.** Statistics: (a) out-of-sample R-squared, which says whether the model predicts better than guessing zero (negative means worse); (b) the rank information coefficient (IC), the correlation between the model's ranking of stocks and the real ranking, where 0 means no skill and values around 0.02 to 0.05 are small. Finance: the Sharpe ratio (return per unit of risk), maximum drawdown (the worst fall from a peak), turnover (how much we trade) and alpha (the return left after removing risk factors), always after costs.

This is a Type A project (free application of AI to a financial problem).

## 2. Data and methodology

**Data.** We use 33,362 transcripts of earnings calls for 685 large US companies (S&P 500 and similar), 2005-2025, from the public dataset [kurry/sp500_earnings_transcripts](https://huggingface.co/datasets/kurry/sp500_earnings_transcripts) (MIT licence, fixed version). Each record has the ticker, the date and time of the call (US Eastern time) and the full text. Daily prices and trading volumes come from Yahoo Finance. It has no data for 89 companies, mostly companies that were later delisted, so we lose them (see Section 4). The daily risk factors come from the [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) and the word list from the [University of Notre Dame](https://sraf.nd.edu/loughranmcdonald-master-dictionary/). After removing short or repeated transcripts and calls without enough price history, we keep 29,228 calls of 576 companies. All code is public and rebuilds every table from these sources.

**Not using the future.** The biggest risk in this kind of study is look-ahead bias: accidentally using information that nobody had yet at the moment of the decision. We prevent it in five ways.

1. *Timing.* The "signal day" is the first trading day whose closing price comes after the call ended (we assume a call lasts one hour). The stock move on that day is one of our inputs.
2. *Trading.* Because that input uses the closing price of the signal day, we open the position one day later, at the next close. The target is the abnormal return over the 60 trading days after that.
3. *Ranks.* We turn every input into a rank (from -0.5 for the lowest to +0.5 for the highest) compared with the previous two years of calls only, never with later calls.
4. *Fixed rules.* The size of every position (1/23 of the capital) and the limits for extreme values are set using data up to 2011 only.
5. *Testing.* The models are trained on the past and tested on the next year, and we leave a gap of 95 days between the two (an "embargo"), so that no 60-day return window is shared between training and testing.

**Inputs.** (i) The stock's abnormal return on the signal day, which stands in for the "surprise" in the results. (ii) Risk measures: size (traded volume in dollars), the stock's own volatility and its sensitivity to the market. (iii) Dictionary tone, for the whole call and separately for the prepared remarks and for the question-and-answer part. (iv) FinBERT tone, from 25 random sentences per call. The stock's expected return is estimated from the factors over the days -250 to -30 before the signal day, so it never uses the event itself. We planned to use the profit surprise from official filings, but the data provider needs a personal contact to allow downloads, so we did not run it; the signal-day return takes its place.

**Models and testing.** We predict the 60-day abnormal return. The simple models (OLS, a standard regression) and the flexible ones (elastic net, a regression that selects variables, and LightGBM, a method that builds many small decision trees) are trained on all past data, and tested year by year from 2012 to 2025. That gives 23,554 predictions on data the models never saw. FinBERT is slow on a computer without a graphics card, so we use it on a random group of 3,000 calls (2,670 in the final sample). All models in that comparison use the same events. To judge whether text helps, we compare each model with and without text on the same events.

**Trading test.** Each month we buy the stocks whose predicted return is in the top 10% of the predictions made in the previous three months, and we sell short those in the bottom 10%. Each position is held 60 trading days. Every position has the same size and is never changed. We charge 0.10% (10 basis points) for every purchase or sale, and test costs from 0 to 0.50%. The main result uses the abnormal return, which removes market effects. For comparison we also report the plain excess return and its alpha. If a strategy puts more than 40% of the stocks on one side, its predictions are almost constant and we discard it; this happened to the elastic net with text.

**Extra checks.** We repeat the test for sub-periods, without 2020, for small, medium and large companies, and with a placebo in which we shuffle the text across companies (20 times).

## 3. Empirical results

**3.1 The market reads the words on the same day (H1).** We look at the stock's abnormal return on the day of the call and ask whether tone explains it. It does. Adding the tone to the risk measures raises R-squared by 1.5 percentage points. The tone of the question-and-answer part matters most: from the lowest to the highest tone rank, the stock move on that day is 1.2 percentage points higher (t-statistic 4.9; values above 2 are usually considered clear). The tone of the prepared remarks matters less (0.4 points, t = 1.7). In the FinBERT group, no FinBERT measure is clearly linked to the move, and FinBERT and the dictionary agree only partly (correlation 0.32).

*Table 1. Stock move on the call day and the tone of the call (risk measures and constant not shown)*

| Variable (rank from -0.5 to 0.5) | Effect | t-statistic |
| --- | --- | --- |
| Tone of the Q&A part | 0.0118 | 4.94 |
| Tone of the prepared remarks | 0.0036 | 1.75 |
| Tone of the whole call | 0.0081 | 2.52 |
| Negative words, whole call | -0.0064 | -2.38 |
| Negative words, Q&A | 0.0071 | 2.77 |
| Uncertainty words, whole call | 0.0042 | 2.25 |
| Uncertainty words, Q&A | -0.0009 | -0.49 |

**3.2 The next 60 days are hard to predict (H2).** Table 2 shows the model ladder on data not used for training. Every model has a negative R-squared. In plain words, each predicts worse than simply guessing zero, so the average 60-day abnormal return cannot be predicted. The ranking skill (IC) is slightly more positive. The linear text models have an IC of about 0.02, but this is not clearly different from zero (t between 1.2 and 1.4).

The key comparison is the same model with and without text. For LightGBM, adding text raises the IC from 0.004 to 0.024. The difference of 0.020 is clear (t = 2.5). For the regression it is 0.022 (t = 1.8) and for the elastic net 0.031 (t = 1.6), but the elastic net without text already has an IC of 0.022. Only one of the three comparisons is clear on its own, and R-squared improves by only 0.11 points. Because we looked at three comparisons, this is a hint, not proof.

The placebo points the same way. If we shuffle the text across companies, R-squared of the regression falls by 0.08 points on average. With the real text it falls by 0.18 points, which means the simple link between text and later returns is unstable over time.

*Table 2. Model ladder on data not used for training: 60-day abnormal return (23,554 events)*

| Model | R-squared vs guessing zero | Rank IC | t-statistic of IC |
| --- | --- | --- | --- |
| L0 Guess zero | 0.00% | n/a | n/a |
| L1 Call-day move + risk measures (regression) | -0.39% | -0.004 | -0.21 |
| L2 L1 + dictionary tone (regression) | -0.58% | 0.018 | 1.21 |
| L2b Tone + risk measures, without call-day move (regression) | -0.56% | 0.020 | 1.36 |
| L4a L1 + tone (elastic net) | -0.31% | -0.008 | -0.36 |
| L4d L1 without text (elastic net) | -0.26% | 0.022 | 0.83 |
| L4b L1 + tone (LightGBM) | -0.35% | 0.024 | 1.68 |
| L4c L1 without text (LightGBM) | -0.46% | 0.004 | 0.30 |

FinBERT (Table 3) is tested on the same 1,873 events for every model. It does not beat the dictionary, and using both together makes things worse. With so few events the test is weak, so this means we found no evidence, not that FinBERT is useless.

*Table 3. FinBERT group, test years 2014-2025 (1,873 events)*

| Model | R-squared | Rank IC | t-statistic of IC |
| --- | --- | --- | --- |
| L1 Call-day move + risk measures | -0.48% | -0.007 | -0.30 |
| L2 L1 + dictionary tone | -0.97% | -0.003 | -0.15 |
| L3 L1 + FinBERT | -0.92% | -0.047 | -1.82 |
| L2 + L3 dictionary and FinBERT | -1.53% | -0.035 | -1.38 |

**3.3 Does it make money after costs?** Table 4 shows the long-short strategies with costs of 0.10% per trade. The strategies without text lose money, and so do the simple text models. The only positive result is LightGBM with text. Before costs its Sharpe ratio is 0.13 (a return of 2.9% a year). After costs it is -0.01. The reason is that we trade a lot: each position lasts only 60 days, so about four times a year each side is replaced, and total yearly trading is 31 times the capital. Costs are therefore the main problem. With costs of 0, 0.05%, 0.10%, 0.20% and 0.50%, the Sharpe ratio is 0.13, 0.06, -0.01, -0.15 and -0.56. The strategy breaks even at about 0.09% per trade. The same model without text is negative at every cost level. The alpha of 4.7% is not clearly different from zero (t = 0.5).

As a benchmark, simply buying every call has a Sharpe ratio of 0.65 on the plain excess return, but its alpha is -2.5% (t = -1.1). That return comes from the market, not from skill. If we split the stocks into five groups by predicted return, the average 60-day abnormal return of LightGBM goes from -0.1% in the lowest group to 0.4% in the highest.

*Table 4. Long-short strategies, test period 2012-2025, cost 0.10% per trade*

| Strategy | Return before costs (yearly) | Sharpe before costs | Return after costs (yearly) | Sharpe after costs | Worst fall (after costs) | Alpha vs risk factors (t-statistic) |
| --- | --- | --- | --- | --- | --- | --- |
| L1 Call-day move | -9.1% | -0.25 | -12.1% | -0.33 | -93.5% | -17.0% (-1.77) |
| L2 + dictionary tone (regression) | -3.3% | -0.14 | -6.3% | -0.27 | -73.7% | -11.6% (-1.59) |
| L2b Tone + risk measures | -2.8% | -0.12 | -5.9% | -0.25 | -71.1% | -12.0% (-1.67) |
| L4b + tone (LightGBM) | 2.9% | 0.13 | -0.3% | -0.01 | -67.3% | 4.7% (0.49) |
| L4c Without text (LightGBM) | -1.3% | -0.06 | -4.4% | -0.20 | -71.2% | -2.1% (-0.30) |
| Benchmark: buy every call (plain excess return) | n/a | n/a | 22.1% | 0.65 | -66.2% | -2.5% (-1.06) |

Returns before and after costs use abnormal returns. The alpha uses the plain excess return of the long-short strategy after costs. The elastic net with text is left out because its predictions are almost constant.

**3.4 Does it hold in other periods and groups?** Table 5 shows that LightGBM with text works best in 2012-2019 (Sharpe after costs 0.45, alpha t = 1.3). It loses in the Covid years (-0.56), and is close to zero in 2022-2025 (-0.02) and without 2020 (0.04). By company size, the Sharpe after costs is 0.20 for small companies, 0.03 for medium and -0.26 for large ones. This fits H3, but no alpha is clear (all |t| below 1.3). The simple models lose almost everywhere, and the Covid years are the worst for every strategy.

*Table 5. Robustness: Sharpe ratio after costs of the long-short abnormal return, cost 0.10% per trade*

| Sample | L1 | L2 | L4b (LightGBM + text) |
| --- | --- | --- | --- |
| 2012-2019 | -0.06 | -0.01 | 0.45 |
| 2020-2021 | -0.53 | -0.52 | -0.56 |
| 2022-2025 | -0.60 | -0.37 | -0.02 |
| Without 2020 | -0.29 | -0.25 | 0.04 |
| Small third (by traded volume) | -0.28 | -0.13 | 0.20 |
| Middle third | -0.35 | -0.13 | 0.03 |
| Large third | -0.24 | -0.40 | -0.26 |

**3.5 Where are the errors?** Stock returns over 60 days are very noisy. The typical size of a move (standard deviation) is 11.4%, while the median absolute move is 5.9%, and the most extreme 1% of events give 26% of all squared errors. With an IC of about 0.02, a model explains only about 0.04% of the variation, which is too little to beat the noise. For LightGBM with text, the IC is 0.038 for small companies (t = 2.0), 0.035 for medium ones (t = 1.8) and -0.007 for large ones. It is 0.039 for calls before 9:30 (t = 2.5), -0.005 for calls during trading hours and 0.028 for calls after 16:00 (t = 2.1). We did not plan these splits, so they are only hints. They suggest that any information sits in smaller companies, which have fewer analysts and cost more to trade.

## 4. Conclusion and implementation risks

**What we found.** For large US companies from 2006 to 2025, the tone of earnings calls is linked to the price move on the day of the call, so the market reads most of the words at once. For the next 60 days, no model predicts better than a guess of zero. A flexible model finds a small signal in the text (IC 0.024; clear when compared with the same model without text), which partly supports H3. But it is the best of several tests, it is not stable across periods, and it is too small to survive costs: after costs the Sharpe ratio is -0.01, the alpha is not clear and the strategy breaks even at about 0.09% per trade. FinBERT does not improve on the dictionary in our 3,000-call group. We do not find the word-based drift reported by Meursault et al. for 2010-2019. The samples, the signals (we use simple tone, they use a model trained on returns) and the surprise measures differ, so our result means we did not find an effect in this design, not that theirs is wrong.

**Limits of the study.** (1) Survivorship: 89 of 685 companies have no prices, mostly delisted ones. Dropping them usually makes results look better, so it does not explain a negative result. (2) FinBERT was used on about 9% of the calls and 25 sentences per call, so its conclusion is weak. (3) Costs are 0.10% per trade, with no fee for short selling and no price impact, and the strategy uses about 1.8 times the capital on each side, which needs financing. (4) We tried several models and groups, and the one clear statistic would not survive a strict correction for multiple tests. (5) An earlier version of this work ranked inputs within each calendar month and sized positions using the average of the whole test, which uses the future. After we corrected this, the result changed from "no signal at all" to the weak LightGBM signal described above.

**What would be needed to use it.** (1) Overfitting and multiple tests: for a signal this weak, any real use needs a design fixed in advance and a long period of untouched data. (2) Data: the transcripts come from public web pages, so their commercial licence must be checked, and the list of companies must be as it was at each date, including those that were delisted. (3) Computing power: scoring about 33,000 calls with FinBERT means about 830,000 sentences; our 75,000 took about an hour on two processor cores, so a graphics card is needed. (4) Trading: trading 31 times the capital every year makes costs the main term, and short-selling limits, capacity and price impact are not modelled. (5) Rules and governance: a model that trades on text needs documented validation, monitoring of changes in language, and controls so that transcripts are used only after they are public.

We recommend not using this signal. A useful next step is a model trained directly to predict returns from text, as in the study by Meursault et al., on a wider set of companies including small ones and with analyst-based surprises, tested with the same strict method.

## Use of generative AI

Claude (Anthropic) was used to brainstorm the topic, search for literature and data sources, write and debug the Python code, run the experiments in a cloud environment, and draft this manuscript and the slides. A second AI tool reviewed the code and flagged look-ahead problems in the input ranks, the position sizes and the trading timing; they were corrected and every result was recomputed. The data, results and every number in the text come from the code in the repository, and I remain responsible for checking and defending all of it.

## Code and data

Repository: add your GitHub link here. It contains `README.md`, `requirements.txt` (fixed versions), `run_all.sh`, the scripts in `src/` and the tables and figures in `results/` and `figures/`, plus the Yahoo price snapshot used. Raw data are downloaded from the public sources below by `src/download_data.py`, which checks them against stored hashes.
