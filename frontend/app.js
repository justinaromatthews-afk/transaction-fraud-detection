const form = document.getElementById("form");
const result = document.getElementById("result");
const submit = form.querySelector('[type="submit"]');

const examples = {
  transfer: { type: "TRANSFER", step: 100, amount: 50000, oldbalanceOrg: 50000,
              newbalanceOrig: 0, oldbalanceDest: 10000, newbalanceDest: 60000 },
  payment:  { type: "PAYMENT", step: 1, amount: 9839.64, oldbalanceOrg: 170136,
              newbalanceOrig: 160296.36, oldbalanceDest: 0, newbalanceDest: 0 },
};

function show(kind, title, detail) {
  result.className = kind;
  document.getElementById("verdict").textContent = title;
  document.getElementById("detail").textContent = detail;
  result.hidden = false;
}

document.querySelectorAll("[data-example]").forEach((button) => {
  button.addEventListener("click", () => {
    for (const [name, value] of Object.entries(examples[button.dataset.example])) {
      form.elements[name].value = value;
    }
    result.hidden = true;
  });
});

form.addEventListener("input", () => { result.hidden = true; });

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  submit.disabled = true;
  result.hidden = true;
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(Object.fromEntries(new FormData(form))),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Request failed.");
    show(
      data.is_fraud ? "fraud" : "legit",
      data.is_fraud ? "Fraudulent transaction" : "Legitimate transaction",
      `Fraud score: ${(data.fraud_probability * 100).toFixed(2)}% ` +
      `(flagged at ${(data.threshold * 100).toFixed(2)}% or higher)`,
    );
  } catch (error) {
    show("error", "Could not check the transaction", error.message);
  } finally {
    submit.disabled = false;
  }
});
