/**
 * app.js
 *
 * Frontend logic for the NT Intertextuality Detector.
 * Handles user input, posts to the FastAPI /search endpoint,
 * and renders results as styled cards with tier badges and scores.
 *
 * No frameworks — plain vanilla JavaScript only.
 */

const API_BASE = "http://localhost:8000";

/**
 * Main search handler. Called when the Search button is clicked.
 * Reads input values, posts to /search, and delegates to renderResults or renderError.
 */
async function doSearch() {
  const verseRefInput = document.getElementById("verse-ref");
  const topKInput = document.getElementById("top-k");
  const searchBtn = document.getElementById("search-btn");

  const verseRef = verseRefInput.value.trim();
  const topK = parseInt(topKInput.value, 10) || 10;

  if (!verseRef) {
    showStatus("Please enter a Romans verse reference, e.g. Romans 3:10.", true);
    return;
  }

  // Disable button and show loading state
  searchBtn.disabled = true;
  showStatus('<span class="loading"></span> Searching…', false);
  hideResults();

  const requestBody = {
    verse_ref: verseRef,
    top_k: topK,
  };

  let responseData = null;

  try {
    const response = await fetch(`${API_BASE}/search`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(requestBody),
    });

    if (!response.ok) {
      let errorDetail = `HTTP ${response.status}`;
      try {
        const errorBody = await response.json();
        if (errorBody.detail) {
          errorDetail = errorBody.detail;
        }
      } catch (_) {
        // Ignore JSON parse failures on error responses
      }
      throw new Error(errorDetail);
    }

    responseData = await response.json();
  } catch (err) {
    renderError(err.message);
    searchBtn.disabled = false;
    return;
  }

  searchBtn.disabled = false;
  hideStatus();
  renderResults(responseData);
}

/**
 * Render a list of allusion result cards into the results section.
 *
 * @param {Object} data - The parsed SearchResponse JSON from the API.
 *                        Expected shape: { romans_ref, romans_text, results, count }
 */
function renderResults(data) {
  const section = document.getElementById("results-section");
  const heading = document.getElementById("results-heading");
  const countSpan = document.getElementById("results-count");
  const container = document.getElementById("results-container");

  // Clear previous results
  container.innerHTML = "";

  heading.textContent = data.romans_ref;
  countSpan.textContent = `${data.count} result${data.count !== 1 ? "s" : ""}`;

  // Source verse card — shows the Romans verse text for direct comparison
  const sourceCard = document.createElement("div");
  sourceCard.className = "source-verse-card";

  const sourceLabel = document.createElement("span");
  sourceLabel.className = "source-label";
  sourceLabel.textContent = "Romans";

  const sourceText = document.createElement("p");
  sourceText.className = "source-text";
  sourceText.textContent = "\u201C" + data.romans_text + "\u201D";

  sourceCard.appendChild(sourceLabel);
  sourceCard.appendChild(sourceText);
  container.appendChild(sourceCard);

  if (data.results.length === 0) {
    const empty = document.createElement("p");
    empty.className = "no-results";
    empty.textContent = "No OT allusions detected above the similarity threshold.";
    container.appendChild(empty);
    section.classList.remove("hidden");
    return;
  }

  for (let i = 0; i < data.results.length; i++) {
    const item = data.results[i];
    const card = buildResultCard(item);
    container.appendChild(card);
  }

  section.classList.remove("hidden");
}

/**
 * Build a DOM element for a single allusion result card.
 *
 * @param {Object} item - An AllusionResult object with:
 *   ot_ref, ot_text, tier, semantic_score, lexical_score
 * @returns {HTMLElement} A div element styled as a result card.
 */
function buildResultCard(item) {
  const card = document.createElement("div");
  card.className = "result-card tier-" + item.tier;

  // Header: reference and tier badge
  const header = document.createElement("div");
  header.className = "card-header";

  const ref = document.createElement("span");
  ref.className = "ot-ref";
  ref.textContent = item.ot_ref;

  const badge = document.createElement("span");
  badge.className = "tier-badge " + item.tier;
  badge.textContent = item.tier;

  header.appendChild(ref);
  header.appendChild(badge);

  // Verse text
  const text = document.createElement("p");
  text.className = "ot-text";
  // Wrap in quotation marks for readability
  text.textContent = "\u201C" + item.ot_text + "\u201D";

  // Score display
  const scores = document.createElement("div");
  scores.className = "scores";

  const semScore = document.createElement("span");
  semScore.className = "score-item";
  semScore.innerHTML =
    '<span class="score-label">semantic: </span>' +
    item.semantic_score.toFixed(4);

  const lexScore = document.createElement("span");
  lexScore.className = "score-item";
  lexScore.innerHTML =
    '<span class="score-label">lexical: </span>' +
    item.lexical_score.toFixed(4);

  scores.appendChild(semScore);
  scores.appendChild(lexScore);

  card.appendChild(header);
  card.appendChild(text);
  card.appendChild(scores);

  return card;
}

/**
 * Display an error message in the status section.
 *
 * @param {string} message - The error text to display.
 */
function renderError(message) {
  showStatus("Error: " + message, true);
}

/**
 * Show a message in the status section.
 *
 * @param {string} html - HTML string to display.
 * @param {boolean} isError - If true, applies error styling.
 */
function showStatus(html, isError) {
  const section = document.getElementById("status-section");
  const msg = document.getElementById("status-message");

  msg.innerHTML = html;

  if (isError) {
    msg.classList.add("error");
  } else {
    msg.classList.remove("error");
  }

  section.classList.remove("hidden");
}

/**
 * Hide the status section.
 */
function hideStatus() {
  const section = document.getElementById("status-section");
  section.classList.add("hidden");
}

/**
 * Hide the results section and clear its content.
 */
function hideResults() {
  const section = document.getElementById("results-section");
  section.classList.add("hidden");
  document.getElementById("results-container").innerHTML = "";
}

// Allow pressing Enter in the verse reference input to trigger search
document.addEventListener("DOMContentLoaded", function () {
  const input = document.getElementById("verse-ref");
  input.addEventListener("keydown", function (event) {
    if (event.key === "Enter") {
      doSearch();
    }
  });
});
