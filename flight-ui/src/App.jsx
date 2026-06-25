import { useState } from "react";

export default function App() {
  const [airline, setAirline] = useState("");
  const [destination, setDestination] = useState("");
  const [date, setDate] = useState("");
  const [time, setTime] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleSubmit = async () => {
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const res = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          airline,
          destination,
          date,
          time,
        }),
      });

      if (!res.ok) {
        throw new Error(`Server error: ${res.status}`);
      }

      const data = await res.json();
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={styles.container}>
      <h1 style={styles.title}>✈️ Flight Risk Predictor</h1>

      <div style={styles.card}>
        <input
          placeholder="Airline (e.g. AA)"
          value={airline}
          onChange={(e) => setAirline(e.target.value)}
          style={styles.input}
        />

        <input
          placeholder="Destination (e.g. DFW)"
          value={destination}
          onChange={(e) => setDestination(e.target.value)}
          style={styles.input}
        />

        <input
          type="date"
          value={date}
          onChange={(e) => setDate(e.target.value)}
          style={styles.input}
        />

        <input
          type="time"
          value={time}
          onChange={(e) => setTime(e.target.value)}
          style={styles.input}
        />

        <button onClick={handleSubmit} style={styles.button}>
          Analyze Flight
        </button>
      </div>

      {loading && <p style={styles.loading}>Analyzing...</p>}

      {error && <p style={styles.error}>Error: {error}</p>}

      {result && (
        <div style={styles.result}>
          <h2>Result</h2>

          <p>
            <strong>Probability:</strong>{" "}
            {Number(result.probability).toFixed(4)}
          </p>

          <p>
            <strong>Final Risk:</strong>{" "}
            {Number(result.final_risk).toFixed(4)}
          </p>

          <p>
            <strong>Risk Level:</strong> {result.risk}
          </p>

          <hr />

          <h3>Weather</h3>
          <p>Temp: {result.weather?.temp}</p>
          <p>Wind: {result.weather?.wind}</p>
          <p>Precip: {result.weather?.precip}</p>
          <p>Visibility: {result.weather?.visibility}</p>
          <p>Severity: {result.weather?.severity}</p>

          <hr />

          <h3>Features</h3>
          <p>Hour: {result.features?.hour}</p>
          <p>Minute: {result.features?.minute}</p>
          <p>Weekday: {result.features?.weekday}</p>

          <hr />

          <h3>Explanations</h3>
          <ul>
            {result.explanations?.length ? (
              result.explanations.map((e, i) => <li key={i}>{e}</li>)
            ) : (
              <li>No explanations</li>
            )}
          </ul>
        </div>
      )}
    </div>
  );
}

const styles = {
  container: {
    fontFamily: "Arial",
    padding: "40px",
    textAlign: "center",
    background: "#0b0f1a",
    minHeight: "100vh",
    color: "white",
  },
  title: {
    fontSize: "32px",
    marginBottom: "20px",
  },
  card: {
    display: "flex",
    flexDirection: "column",
    gap: "10px",
    maxWidth: "300px",
    margin: "0 auto",
  },
  input: {
    padding: "10px",
    borderRadius: "8px",
    border: "none",
  },
  button: {
    padding: "10px",
    borderRadius: "8px",
    border: "none",
    background: "#3b82f6",
    color: "white",
    cursor: "pointer",
  },
  result: {
    marginTop: "30px",
    padding: "20px",
    background: "#111827",
    borderRadius: "10px",
    maxWidth: "500px",
    marginLeft: "auto",
    marginRight: "auto",
  },
  loading: {
    marginTop: "20px",
  },
  error: {
    marginTop: "20px",
    color: "red",
  },
};