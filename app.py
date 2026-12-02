"""Bilingual Streamlit interface for synthetic claim scoring."""

import pandas as pd
from sklearn.calibration import calibration_curve
import streamlit as st

from demo import STAGES, evaluate, train


@st.cache_resource
def trained_demo():
    return train()


st.set_page_config(page_title="Insurance Fraud Scoring Demo", page_icon="📊", layout="wide")
language = st.sidebar.radio("语言 / Language", ["中文", "English"], key="language")


def copy(zh, en):
    return zh if language == "中文" else en


stage_names = {
    "T0": copy("T0 · 报案初筛", "T0 · At intake"),
    "T1": copy("T1 · 资料核验后", "T1 · After document review"),
}
stage = st.sidebar.radio(copy("评分阶段", "Scoring stage"), tuple(STAGES),
                        format_func=stage_names.get, key="stage")
missed_cost = st.sidebar.slider(copy("漏掉一笔欺诈的假设成本", "Assumed cost of a missed fraud"),
                                min_value=1, max_value=20, value=5, key="missed_cost")
st.sidebar.caption(copy("误报一笔的假设成本为 1。", "An unnecessary referral costs 1 unit."))
threshold = 1 / (1 + missed_cost)

st.title(copy("车险理赔欺诈识别", "Motor Insurance Fraud Scoring"))
st.caption(copy("两阶段评分 · 时间外评估 · 合成数据演示",
                "Two-stage scoring · Out-of-time evaluation · Synthetic data"))

models, parts = trained_demo()
model = models[stage]
holdout = parts["test"]
raw, calibrated = model.predict(holdout)
metrics = evaluate(holdout["label"], calibrated, threshold, missed_cost=missed_cost)

columns = st.columns(4)
columns[0].metric("ROC AUC", f"{metrics['roc_auc']:.3f}")
columns[1].metric(copy("平均精确率", "Average precision"), f"{metrics['average_precision']:.3f}")
columns[2].metric(copy("复核阈值", "Referral threshold"), f"{threshold:.1%}")
columns[3].metric(copy("测试集转复核比例", "Holdout referral rate"), f"{metrics['flag_rate']:.1%}")

score_tab, assessment_tab = st.tabs([copy("单笔评分", "Score a claim"), copy("测试集评估", "Holdout evaluation")])

fields = {
    "claim_value": (copy("理赔金额（模拟单位）", "Claim amount (synthetic units)"), 3600.0, 100.0),
    "report_delay": (copy("报案延迟（天）", "Reporting delay (days)"), 4, 1),
    "policy_age_months": (copy("保单已生效（月）", "Policy age (months)"), 28, 1),
    "recent_claims": (copy("历史近期理赔次数", "Recent claims"), 1, 1),
    "document_gaps": (copy("资料缺项数", "Missing documents"), 2, 1),
    "estimate_difference": (copy("估价差异比例", "Estimate difference fraction"), 0.25, 0.01),
}
with score_tab:
    st.subheader(stage_names[stage])
    st.write(copy("修改这组模拟输入，查看校准后的风险分数和分流结果。",
                  "Edit these synthetic inputs to see the calibrated score and referral outcome."))
    inputs = {}
    input_columns = st.columns(2)
    for index, field in enumerate(STAGES[stage]):
        label, default, step = fields[field]
        bound = 1.0 if field == "estimate_difference" else None
        inputs[field] = input_columns[index % 2].number_input(
            label, min_value=type(default)(0), max_value=bound,
            value=default, step=step, key=field,
        )
    _, probabilities = model.predict(pd.DataFrame([inputs]), strict=True)
    score = probabilities[0]
    result_columns = st.columns(2)
    result_columns[0].metric(copy("校准风险分数", "Calibrated risk score"), f"{score:.1%}")
    result = copy("转人工复核", "Refer for review") if score >= threshold else copy("常规流程", "Standard queue")
    result_columns[1].metric(copy("模拟分流结果", "Simulated routing"), result)

with assessment_tab:
    st.subheader(copy("时间外测试集", "Out-of-time holdout"))
    st.caption(copy(f"共 {len(holdout):,} 笔理赔。成本采用误报和漏报的假设值。",
                    f"{len(holdout):,} claims. Costs use the hypothetical false-positive and false-negative weights."))
    raw_name = copy("原始评分", "Raw")
    calibrated_name = copy("校准评分", "Calibrated")
    chart_rows = []
    for name, probabilities in [(raw_name, raw), (calibrated_name, calibrated)]:
        fraction, predicted = calibration_curve(holdout["label"], probabilities, n_bins=8, strategy="quantile")
        chart_rows.extend({"average_score": x, "observed_rate": y, "series": name}
                          for x, y in zip(predicted, fraction))
    chart_rows.extend({"average_score": x, "observed_rate": x, "series": copy("完美校准参考线", "Ideal")}
                      for x in (0.0, 1.0))
    st.line_chart(pd.DataFrame(chart_rows), x="average_score", y="observed_rate", color="series",
                  x_label=copy("分组平均预测概率", "Mean predicted probability"),
                  y_label=copy("实际为正例的比例", "Observed positive fraction"), width="stretch")
    summary = pd.DataFrame([
        evaluate(holdout["label"], raw, threshold, missed_cost=missed_cost),
        metrics,
    ], index=[raw_name, calibrated_name])
    summary = summary[["brier", "tp", "fp", "fn", "tn", "scenario_cost"]]
    summary.columns = [copy("Brier 分数 ↓", "Brier score ↓"), "TP", "FP", "FN", "TN",
                       copy("模拟总成本", "Scenario cost")]
    st.dataframe(summary.round(4), width="stretch")

st.caption(copy("所有数据独立合成。分数和阈值仅用于演示，实际理赔不适用。",
                "All data is synthetic. Scores and thresholds are intended for demonstration only."))
