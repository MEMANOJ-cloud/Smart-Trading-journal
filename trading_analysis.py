from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
EXCEL_PATH = BASE_DIR / "trades.xlsx"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# 1. Load & validate
trades = pd.read_excel(EXCEL_PATH, sheet_name="Trades")
trades["Trade_Date"] = pd.to_datetime(trades["Trade_Date"])

required_cols = [
    "Trade_ID", "Trade_Date", "Market",
    "Position", "Entry_Price", "Exit_Price",
    "Quantity", "Contract_Multiplier",
    "Fees", "FX_to_INR", "Strategy", "Emotion"
]
missing = [c for c in required_cols if c not in trades.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

# 2. Recalculate derived metrics directly in Python (avoids Excel formula NaNs)
trades["Position"] = (
    trades["Position"].astype(str).str.strip().str.upper()
)

is_long = trades["Position"] == "LONG"
price_diff = np.where(
    is_long,
    trades["Exit_Price"] - trades["Entry_Price"],
    trades["Entry_Price"] - trades["Exit_Price"],
)

trades["Gross_PnL_Quote"] = price_diff * trades["Quantity"] * trades["Contract_Multiplier"]
trades["Net_PnL_Quote"] = trades["Gross_PnL_Quote"] - trades["Fees"].fillna(0)
trades["Net_PnL_INR"] = trades["Net_PnL_Quote"] * trades["FX_to_INR"].fillna(1)
trades["Capital_Deployed_INR"] = (
    trades["Entry_Price"]
    * trades["Quantity"]
    * trades["Contract_Multiplier"]
    * trades["FX_to_INR"].fillna(1)
)
trades["Return_Pct"] = np.where(
    trades["Capital_Deployed_INR"] != 0,
    trades["Net_PnL_INR"] / trades["Capital_Deployed_INR"],
    0.0,
)
trades["Outcome"] = np.where(
    trades["Net_PnL_INR"] > 0,
    "Win",
    np.where(trades["Net_PnL_INR"] < 0, "Loss", "Breakeven"),
)
trades["Month"] = trades["Trade_Date"].dt.to_period("M").astype(str)

if {"Stop_Loss", "Target_Price"}.issubset(trades.columns):
    risk = (trades["Entry_Price"] - trades["Stop_Loss"]).abs()
    reward = (trades["Target_Price"] - trades["Entry_Price"]).abs()
    trades["Planned_RR"] = np.where(risk > 0, reward / risk, np.nan)

# 3. Core KPIs
total_trades = len(trades)
wins = (trades["Outcome"] == "Win").sum()
losses = (trades["Outcome"] == "Loss").sum()
win_rate = wins / total_trades if total_trades else 0.0

gross_profit = trades.loc[trades["Net_PnL_INR"] > 0, "Net_PnL_INR"].sum()
gross_loss = trades.loc[trades["Net_PnL_INR"] < 0, "Net_PnL_INR"].abs().sum()
profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf

net_pnl_inr = trades["Net_PnL_INR"].sum()
avg_pnl_inr = trades["Net_PnL_INR"].mean()
median_pnl_inr = trades["Net_PnL_INR"].median()
std_pnl_inr = trades["Net_PnL_INR"].std()

# Max drawdown on cumulative INR PnL
trades = trades.sort_values("Trade_Date").reset_index(drop=True)
trades["Cum_PnL_INR"] = trades["Net_PnL_INR"].cumsum()
trades["Running_Max_INR"] = trades["Cum_PnL_INR"].cummax()
trades["Drawdown_INR"] = trades["Cum_PnL_INR"] - trades["Running_Max_INR"]
max_drawdown_inr = trades["Drawdown_INR"].min()

print("=== OVERALL PERFORMANCE (INR) ===")
print(f"Trades: {total_trades} | Wins: {wins} | Losses: {losses} | Win Rate: {win_rate:.1%}")
print(f"Net PnL: {net_pnl_inr:,.2f} | Profit Factor: {profit_factor:.2f} | Max Drawdown: {max_drawdown_inr:,.2f}")
print(f"Mean PnL: {avg_pnl_inr:,.2f} | Median PnL: {median_pnl_inr:,.2f} | Std Dev: {std_pnl_inr:,.2f}\n")

def breakdown(col: str) -> pd.DataFrame:
    grp = trades.groupby(col, dropna=False).agg(
        Trades=("Trade_ID", "count"),
        Win_Rate=("Outcome", lambda s: (s == "Win").mean()),
        Net_PnL_INR=("Net_PnL_INR", "sum"),
        Avg_Return_Pct=("Return_Pct", "mean"),
    )
    return grp.sort_values("Net_PnL_INR", ascending=False)

market_summary = breakdown("Market")
strategy_summary = breakdown("Strategy")
emotion_summary = breakdown("Emotion")
monthly_summary = (
    trades.groupby("Month", dropna=False)
    .agg(Trades=("Trade_ID", "count"), Net_PnL_INR=("Net_PnL_INR", "sum"))
    .sort_index()
)

print("=== BY MARKET ===")
print(market_summary.round({"Win_Rate": 3, "Net_PnL_INR": 2, "Avg_Return_Pct": 4}), "\n")

print("=== BY STRATEGY ===")
print(strategy_summary.round({"Win_Rate": 3, "Net_PnL_INR": 2, "Avg_Return_Pct": 4}), "\n")

if "Followed_Plan" in trades.columns:
    print("=== PLAN COMPLIANCE ===")
    print(breakdown("Followed_Plan").round({"Win_Rate": 3, "Net_PnL_INR": 2, "Avg_Return_Pct": 4}), "\n")

# 4. Save clean dataset & summary tables
trades.to_csv(OUTPUT_DIR / "trades_cleaned.csv", index=False)
with pd.ExcelWriter(OUTPUT_DIR / "analysis_summary.xlsx", engine="openpyxl") as writer:
    market_summary.to_excel(writer, sheet_name="By_Market")
    strategy_summary.to_excel(writer, sheet_name="By_Strategy")
    emotion_summary.to_excel(writer, sheet_name="By_Emotion")
    monthly_summary.to_excel(writer, sheet_name="Monthly_PnL")

# 5. Generate 4-panel resume/portfolio chart
plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Smart Trading Journal — 2026 Performance Analysis", fontsize=15, fontweight="bold")

# Equity curve & drawdown
ax = axes[0, 0]
ax.plot(trades["Trade_Date"], trades["Cum_PnL_INR"], color="#1F3A52", linewidth=2, label="Cumulative PnL")
ax.fill_between(trades["Trade_Date"], trades["Cum_PnL_INR"], trades["Running_Max_INR"], color="#D9534F", alpha=0.2, label="Drawdown")
ax.set_title("Equity Curve & Drawdown (INR)")
ax.set_ylabel("INR")
ax.legend(loc="upper left")

# Net PnL by Market
ax = axes[0, 1]
colors = ["#2B5B6C" if v >= 0 else "#C0392B" for v in market_summary["Net_PnL_INR"]]
ax.bar(market_summary.index, market_summary["Net_PnL_INR"], color=colors)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("Net PnL by Market (INR)")
ax.set_ylabel("INR")

# Win Rate by Emotion
ax = axes[1, 0]
emo_sorted = emotion_summary.sort_values("Win_Rate", ascending=True)
ax.barh(emo_sorted.index, emo_sorted["Win_Rate"] * 100, color="#3E7CB1")
ax.set_title("Win Rate by Emotion (%)")
ax.set_xlabel("Win Rate (%)")

# Monthly Net PnL
ax = axes[1, 1]
m_colors = ["#2E7D32" if v >= 0 else "#C62828" for v in monthly_summary["Net_PnL_INR"]]
ax.bar(monthly_summary.index, monthly_summary["Net_PnL_INR"], color=m_colors)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("Monthly Net PnL (INR)")
ax.set_ylabel("INR")
ax.tick_params(axis="x", rotation=45)

plt.tight_layout(rect=[0, 0, 1, 0.95])
chart_path = OUTPUT_DIR / "trading_dashboard.png"
plt.savefig(chart_path, dpi=200)
plt.close()
print(f"Saved cleaned CSV, Excel summary, and chart to: {OUTPUT_DIR}")