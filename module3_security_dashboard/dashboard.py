
import streamlit as st
import pandas as pd

from attack_simulation import (
    simulate_client_behavior,
    generate_attack_report
)

from byzantine_detection import detect_suspicious_clients

from benchmarking import (
    calculate_communication_overhead,
    calculate_training_time,
    generate_benchmark_report
)


st.set_page_config(
    page_title="Federated Swarm Security Dashboard",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Privacy-Preserving Federated Swarm Intelligence")
st.subheader("Module 3 - Security & Performance Dashboard")


# Client simulation
clients = simulate_client_behavior()

# Suspicious client detection
suspicious = detect_suspicious_clients(clients)

# Attack report
report = generate_attack_report(clients, suspicious)


# Benchmark calculations
communication_overhead = calculate_communication_overhead(500, 300)
training_time = calculate_training_time(10, 25)

benchmark_report = generate_benchmark_report(
    federated_training_time=20,
    centralized_training_time=15,
    communication_overhead_kb=communication_overhead
)


# Client Participation
st.header("Client Participation")

col1, col2, col3 = st.columns(3)

col1.metric("Total Clients", report["total_clients"])
col2.metric("Normal Clients", report["normal_clients"])
col3.metric("Suspicious Clients", report["suspicious_clients"])


# Client Participation Chart
st.subheader("Client Status Chart")

client_chart_data = pd.DataFrame({
    "Client Type": ["Normal Clients", "Suspicious Clients"],
    "Count": [
        report["normal_clients"],
        report["suspicious_clients"]
    ]
})

st.bar_chart(
    client_chart_data.set_index("Client Type")
)


# Security Monitoring
st.header("Security Monitoring")

if suspicious:
    st.warning("Suspicious client activity detected.")

    for client in suspicious:
        st.write(
            f"Client: {client['client_id']} | "
            f"Reasons: {', '.join(client['reasons'])}"
        )
else:
    st.success("No suspicious clients detected.")


# Suspicious Client Chart
st.subheader("Suspicious Client Analysis")

suspicious_chart_data = pd.DataFrame({
    "Client ID": [
        client["client_id"] for client in suspicious
    ],
    "Issues": [
        len(client["reasons"]) for client in suspicious
    ]
})

if not suspicious_chart_data.empty:
    st.bar_chart(
        suspicious_chart_data.set_index("Client ID")
    )


# Performance Evaluation
st.header("Performance Evaluation")

col4, col5, col6 = st.columns(3)

col4.metric(
    "Communication Overhead",
    f"{communication_overhead} KB"
)

col5.metric(
    "Training Time",
    f"{training_time} seconds"
)

col6.metric(
    "Federated Training Time",
    f"{benchmark_report['federated_training_time']} seconds"
)


# Attack Simulation Report
st.header("Attack Simulation Report")
st.json(report)


# Benchmark Report
st.header("Benchmark Report")
st.json(benchmark_report)


# Training Comparison Chart
st.header("Training Time Comparison")

training_chart_data = pd.DataFrame({
    "Training Method": ["Federated", "Centralized"],
    "Time (Seconds)": [
        benchmark_report["federated_training_time"],
        benchmark_report["centralized_training_time"]
    ]
})

st.bar_chart(
    training_chart_data.set_index("Training Method")
)

st.success("Security Dashboard Loaded Successfully!")
