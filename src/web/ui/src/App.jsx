import { useEffect, useMemo, useState } from "react";
import "./App.css";

const API_BASE = "http://127.0.0.1:8000/api/v1";
const ACTIVE_SEASON = "25/26";

const LEAGUE_META = {
  EPL: {
    label: "Premier League",
  },
  LaLiga: {
    label: "La Liga",
  },
};

function parseDate(value) {
  if (!value) return null;
  const d = new Date(value);
  return Number.isNaN(d.getTime()) ? null : d;
}

function formatDate(value) {
  const d = parseDate(value);
  if (!d) return "Date unavailable";
  return d.toLocaleString("en-GB", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function formatShortDate(value) {
  const d = parseDate(value);
  if (!d) return "Date unavailable";
  return d.toLocaleDateString("en-GB", {
    day: "2-digit",
    month: "short",
  });
}

function getPredictionLabel(pred, homeTeam, awayTeam) {
  if (pred === "H") return `${homeTeam} Win`;
  if (pred === "A") return `${awayTeam} Win`;
  return "Draw";
}

function getConfidenceClass(confidence) {
  const value = String(confidence || "").toLowerCase();
  if (value === "high") return "confidence-high";
  if (value === "medium") return "confidence-medium";
  return "confidence-low";
}

function normaliseTeamName(value) {
  return String(value || "").trim().toLowerCase();
}

function stripDiacritics(value) {
  return String(value || "")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "");
}

function simplifyTeamName(value) {
  return stripDiacritics(String(value || ""))
    .toLowerCase()
    .replace(/&/g, " and ")
    .replace(/\b(fc|cf|rcd|rc|ca|cd|afc|sc|de|club|futbol|football|c f)\b/g, " ")
    .replace(/[^a-z0-9]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function getMatchOutcomeForTeam(match, teamName) {
  const team = normaliseTeamName(teamName);
  const home = normaliseTeamName(match.home_team);
  const away = normaliseTeamName(match.away_team);

  if (!team || (team !== home && team !== away)) return null;

  const hg = Number(match.home_goals);
  const ag = Number(match.away_goals);

  if (Number.isNaN(hg) || Number.isNaN(ag)) {
    return {
      code: "-",
      label: "No score data",
      opponent: team === home ? match.away_team : match.home_team,
      venue: team === home ? "H" : "A",
      date: match.date,
    };
  }

  let code = "D";
  if (team === home) {
    code = hg > ag ? "W" : hg < ag ? "L" : "D";
  } else {
    code = ag > hg ? "W" : ag < hg ? "L" : "D";
  }

  return {
    code,
    label: code === "W" ? "Win" : code === "L" ? "Loss" : "Draw",
    opponent: team === home ? match.away_team : match.home_team,
    venue: team === home ? "H" : "A",
    date: match.date,
  };
}

function getTeamLastFive(completedMatches, teamName) {
  const team = normaliseTeamName(teamName);

  return [...completedMatches]
    .filter((match) => {
      const home = normaliseTeamName(match.home_team);
      const away = normaliseTeamName(match.away_team);
      return home === team || away === team;
    })
    .sort((a, b) => {
      const da = parseDate(a.date)?.getTime() || 0;
      const db = parseDate(b.date)?.getTime() || 0;
      return db - da;
    })
    .slice(0, 5)
    .map((match) => ({
      ...match,
      team_view: getMatchOutcomeForTeam(match, teamName),
    }));
}

function getTeamStanding(standings, teamName) {
  const target = normaliseTeamName(teamName);
  return standings.find((row) => normaliseTeamName(row.team) === target) || null;
}

function getMatchXg(match, side) {
  const candidates =
    side === "home"
      ? ["home_xg", "xg_home", "HomeXG", "homeXG", "hxg"]
      : ["away_xg", "xg_away", "AwayXG", "awayXG", "axg"];

  for (const key of candidates) {
    const raw = match?.[key];
    const num = Number(raw);
    if (!Number.isNaN(num)) return num;
  }
  return null;
}

function getTeamXgSummary(completedMatches, teamName) {
  const target = normaliseTeamName(teamName);

  const relevant = completedMatches
    .filter((match) => {
      const home = normaliseTeamName(match.home_team);
      const away = normaliseTeamName(match.away_team);
      return home === target || away === target;
    })
    .sort((a, b) => {
      const da = parseDate(a.date)?.getTime() || 0;
      const db = parseDate(b.date)?.getTime() || 0;
      return db - da;
    })
    .slice(0, 5);

  let xgForTotal = 0;
  let xgAgainstTotal = 0;
  let counted = 0;

  relevant.forEach((match) => {
    const home = normaliseTeamName(match.home_team);
    const isHome = home === target;

    const xgFor = getMatchXg(match, isHome ? "home" : "away");
    const xgAgainst = getMatchXg(match, isHome ? "away" : "home");

    if (xgFor !== null && xgAgainst !== null) {
      xgForTotal += xgFor;
      xgAgainstTotal += xgAgainst;
      counted += 1;
    }
  });

  if (counted === 0) {
    return {
      available: false,
      matchesUsed: 0,
      avgXgFor: null,
      avgXgAgainst: null,
    };
  }

  return {
    available: true,
    matchesUsed: counted,
    avgXgFor: xgForTotal / counted,
    avgXgAgainst: xgAgainstTotal / counted,
  };
}

function TeamLogo({ src, alt, size = 24, className = "" }) {
  if (!src) {
    return (
      <span
        className={`team-logo-fallback ${className}`.trim()}
        style={{ width: size, height: size }}
        aria-hidden="true"
      >
        ⚽
      </span>
    );
  }

  return (
    <img
      src={src}
      alt={alt}
      className={`team-logo ${className}`.trim()}
      style={{ width: size, height: size }}
      loading="lazy"
      referrerPolicy="no-referrer"
      onError={(e) => {
        e.currentTarget.onerror = null;
        e.currentTarget.src = "data:image/gif;base64,R0lGODlhAQABAAAAACw=";
      }}
    />
  );
}

function TeamButton({ team, onClick, logoUrl }) {
  return (
    <button
      type="button"
      className="team-link-btn"
      onClick={(e) => {
        e.stopPropagation();
        onClick(team);
      }}
      title={`Open ${team} insight`}
    >
      <span className="team-link-content">
        <TeamLogo src={logoUrl} alt={team} size={22} />
        <span>{team}</span>
      </span>
    </button>
  );
}

function ProbabilityBar({ label, value }) {
  const pct = Math.max(0, Math.min(100, Number(value || 0) * 100));

  return (
    <div className="prob-row">
      <div className="prob-row-top">
        <span>{label}</span>
        <span>{pct.toFixed(1)}%</span>
      </div>
      <div className="prob-track">
        <div className="prob-fill" style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

function MonteCarloPanel({ data }) {
  if (!data) return null;

  const rows = [
    {
      label: "Home Win",
      count: data.home_win_sim,
      pct: data.home_win_pct,
    },
    {
      label: "Draw",
      count: data.draw_sim,
      pct: data.draw_pct,
    },
    {
      label: "Away Win",
      count: data.away_win_sim,
      pct: data.away_win_pct,
    },
  ];

  return (
    <div className="simulation-panel">
      <div className="simulation-head">
        <div>
          <div className="simulation-eyebrow">Monte Carlo Simulation</div>
          <h3>{Number(data.simulations || 0).toLocaleString()} simulated matches</h3>
        </div>
        <div className="simulation-badge">Confidence Support</div>
      </div>

      <div className="simulation-grid">
        {rows.map((row) => {
          const pct = Math.max(0, Math.min(100, Number(row.pct || 0)));
          return (
            <div key={row.label} className="simulation-card">
              <div className="simulation-row-top">
                <span>{row.label}</span>
                <strong>{pct.toFixed(1)}%</strong>
              </div>
              <div className="simulation-count">{Number(row.count || 0).toLocaleString()} outcomes</div>
              <div className="simulation-track">
                <div className="simulation-fill" style={{ width: `${pct}%` }} />
              </div>
            </div>
          );
        })}
      </div>

      {Array.isArray(data.top_scorelines) && data.top_scorelines.length > 0 ? (
        <div className="scoreline-panel">
          <div className="scoreline-title">Most Likely Scorelines</div>
          <div className="scoreline-list">
            {data.top_scorelines.slice(0, 4).map((item) => (
              <div key={item.score} className="scoreline-chip">
                <span>{item.score}</span>
                <strong>{Number(item.pct || 0).toFixed(1)}%</strong>
              </div>
            ))}
          </div>
        </div>
      ) : null}
    </div>
  );
}

function SectionTitle({ eyebrow, title, subtitle }) {
  return (
    <div className="section-title">
      {eyebrow ? <div className="section-eyebrow">{eyebrow}</div> : null}
      <h2>{title}</h2>
      {subtitle ? <p>{subtitle}</p> : null}
    </div>
  );
}

function openTab(tab, setActiveTab, setError, setFixturesInfo) {
  setActiveTab(tab);
  setError("");
  setFixturesInfo("");
}

function sameFixture(aHome, aAway, bHome, bAway) {
  return (
    normaliseTeamName(aHome) === normaliseTeamName(bHome) &&
    normaliseTeamName(aAway) === normaliseTeamName(bAway)
  );
}

function getLeagueLabel(leagueCode) {
  return LEAGUE_META[leagueCode]?.label || leagueCode;
}

function getTeamLogo(teamLogos, teamName) {
  const exact = teamLogos[String(teamName || "").trim()];
  if (exact) return exact;

  const simple = simplifyTeamName(teamName);
  if (teamLogos[simple]) return teamLogos[simple];

  const found = Object.entries(teamLogos).find(([key]) => {
    if (!key || !simple) return false;
    return key === simple || key.includes(simple) || simple.includes(key);
  });

  return found?.[1] || "";
}

function App() {
  const [activeTab, setActiveTab] = useState("dashboard");
  const [league, setLeague] = useState("EPL");

  const [fixtures, setFixtures] = useState([]);
  const [completedMatches, setCompletedMatches] = useState([]);
  const [standings, setStandings] = useState([]);
  const [topPlayers, setTopPlayers] = useState([]);
  const [loadingStats, setLoadingStats] = useState(false);
  const [teamLogos, setTeamLogos] = useState({});
  const [leagueLogo, setLeagueLogo] = useState("");

  const [homeTeam, setHomeTeam] = useState("");
  const [awayTeam, setAwayTeam] = useState("");

  const [result, setResult] = useState(null);
  const [selectedTeam, setSelectedTeam] = useState("");

  const [fixturesInfo, setFixturesInfo] = useState("");
  const [error, setError] = useState("");

  const [loadingFixtures, setLoadingFixtures] = useState(false);
  const [loadingStandings, setLoadingStandings] = useState(false);
  const [loadingPrediction, setLoadingPrediction] = useState(false);

  useEffect(() => {
    loadFixtures(league);
    loadStandings(league);
    loadTopPlayers(league);
    setResult(null);
    setError("");
    setSelectedTeam("");
  }, [league]);

  function handleTeamSelect(team) {
    setSelectedTeam(team);
    setActiveTab("dashboard");
    setError("");
    setFixturesInfo("");
  }

  useEffect(() => {
    if (!fixtures.length) return;

    const homeExists = fixtures.some(
      (f) => normaliseTeamName(f.home_team) === normaliseTeamName(homeTeam)
    );

    if (!homeTeam || !homeExists) {
      setHomeTeam(fixtures[0].home_team || "");
      setAwayTeam(fixtures[0].away_team || "");
      return;
    }

    const validAway = fixtures.some(
      (f) =>
        normaliseTeamName(f.home_team) === normaliseTeamName(homeTeam) &&
        normaliseTeamName(f.away_team) === normaliseTeamName(awayTeam)
    );

    if (!validAway) {
      const firstForHome = fixtures.find(
        (f) => normaliseTeamName(f.home_team) === normaliseTeamName(homeTeam)
      );
      setAwayTeam(firstForHome?.away_team || "");
    }
  }, [fixtures, homeTeam, awayTeam]);

  async function loadFixtures(selectedLeague) {
    setLoadingFixtures(true);
    setFixturesInfo("");
    setError("");
    setResult(null);

    try {
      const [savedRes, fixtureRes] = await Promise.all([
        fetch(
          `${API_BASE}/predict/remaining?league=${encodeURIComponent(
            selectedLeague
          )}&season=${encodeURIComponent(ACTIVE_SEASON)}`
        ),
        fetch(
          `${API_BASE}/predict/fixtures?league=${encodeURIComponent(
            selectedLeague
          )}&season=${encodeURIComponent(ACTIVE_SEASON)}`
        ),
      ]);

      const savedData = await savedRes.json();
      const fixtureData = await fixtureRes.json();

      if (!savedRes.ok) {
        throw new Error(savedData.detail || "Failed to load saved predictions.");
      }

      const savedRows = Array.isArray(savedData.predictions) ? savedData.predictions : [];
      const completedRows =
        fixtureRes.ok && Array.isArray(fixtureData.completed_matches)
          ? fixtureData.completed_matches
          : [];

      const csvFixtures = savedRows.map((row, idx) => ({
        id: `${row.home_team}-${row.away_team}-${row.match_date || idx}`,
        league: row.league,
        season: row.season,
        home_team: row.home_team,
        away_team: row.away_team,
        date: row.match_date,
        played: row.match_status === "played",
        prediction: row.pred,
        prediction_label: row.pred_label,
        p_home: Number(row.probs?.H ?? 0),
        p_draw: Number(row.probs?.D ?? 0),
        p_away: Number(row.probs?.A ?? 0),
        ai_analysis: row.explanation || "",
        raw: row,
      }));

      setFixtures(csvFixtures);
      setCompletedMatches(completedRows);

      if (csvFixtures.length === 0) {
        setFixturesInfo("No fixtures were returned.");
        setHomeTeam("");
        setAwayTeam("");
      } else {
        setFixturesInfo(`${csvFixtures.length} fixtures loaded successfully.`);
        setHomeTeam(csvFixtures[0].home_team || "");
        setAwayTeam(csvFixtures[0].away_team || "");
      }
    } catch (err) {
      setFixtures([]);
      setCompletedMatches([]);
      setHomeTeam("");
      setAwayTeam("");
      setError(err.message || "Could not load fixtures.");
    } finally {
      setLoadingFixtures(false);
    }
  }

  async function loadStandings(selectedLeague) {
    setLoadingStandings(true);
    try {
      const res = await fetch(
        `${API_BASE}/standings?league=${encodeURIComponent(selectedLeague)}`
      );
      const data = await res.json();

      if (!res.ok) {
        throw new Error(data.detail || "Failed to load standings.");
      }

      const table = Array.isArray(data.table) ? data.table : [];
      setStandings(table);
      setLeagueLogo(data.league_logo || "");

      const logoMap = {};
      table.forEach((row) => {
        if (!row?.team) return;
        const directName = String(row.team).trim();
        const simpleName = simplifyTeamName(row.team);
        if (row.logo) {
          logoMap[directName] = row.logo;
          if (simpleName) logoMap[simpleName] = row.logo;
        }
      });
      setTeamLogos(logoMap);
    } catch (err) {
      setStandings([]);
      setLeagueLogo("");
      setTeamLogos({});
      setError(err.message || "Could not load standings.");
    } finally {
      setLoadingStandings(false);
    }
  }

  async function loadTopPlayers(selectedLeague) {
    setLoadingStats(true);

    try {
      const res = await fetch(
        `${API_BASE}/stats/top-players?league=${encodeURIComponent(selectedLeague)}`
      );
      const data = await res.json();

      if (!res.ok) {
        throw new Error(data.detail || "Failed to load player statistics.");
      }

      setTopPlayers(Array.isArray(data.players) ? data.players : []);
    } catch (err) {
      console.error("Top players error:", err);
      setTopPlayers([]);
    } finally {
      setLoadingStats(false);
    }
  }

  async function requestPrediction(selectedHomeTeam, selectedAwayTeam) {
    setError("");
    setResult(null);

    if (!selectedHomeTeam || !selectedAwayTeam) {
      setError("Please select both a home team and an away team.");
      return;
    }

    if (normaliseTeamName(selectedHomeTeam) === normaliseTeamName(selectedAwayTeam)) {
      setError("Home and away team cannot be the same.");
      return;
    }

    setLoadingPrediction(true);

    try {
      const res = await fetch(`${API_BASE}/predict/match`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          league,
          home_team: selectedHomeTeam,
          away_team: selectedAwayTeam,
          season: ACTIVE_SEASON,
        }),
      });

      const data = await res.json();

      if (!res.ok) {
        throw new Error(data.detail || "Could not generate prediction.");
      }

      setHomeTeam(selectedHomeTeam);
      setAwayTeam(selectedAwayTeam);
      setResult(data);
      setActiveTab("prediction");
      setFixturesInfo(
        data.saved_prediction_id
          ? `Prediction saved successfully.`
          : "Prediction generated successfully."
      );
    } catch (err) {
      setError(err.message || "Could not load prediction.");
    } finally {
      setLoadingPrediction(false);
    }
  }

  async function handlePredict() {
    await requestPrediction(homeTeam, awayTeam);
  }

  function selectFixture(fixture) {
    const nextHomeTeam = fixture.home_team || "";
    const nextAwayTeam = fixture.away_team || "";

    setHomeTeam(nextHomeTeam);
    setAwayTeam(nextAwayTeam);
    setError("");
    setResult(null);
    setActiveTab("predict");
    setFixturesInfo(
      nextHomeTeam && nextAwayTeam
        ? `${nextHomeTeam} vs ${nextAwayTeam} selected.`
        : "Fixture selected."
    );
  }

  async function handleQuickFixturePrediction(fixture) {
    if (!fixture) return;
    await requestPrediction(fixture.home_team || "", fixture.away_team || "");
  }

  const futureFixtures = useMemo(() => fixtures, [fixtures]);

  const spotlightFixtures = useMemo(() => {
    return futureFixtures.slice(0, 6);
  }, [futureFixtures]);

  const fixtureGrid = useMemo(() => {
    return futureFixtures.slice(0, 12);
  }, [futureFixtures]);

  const homeTeamOptions = useMemo(() => {
    return [...new Set(fixtures.map((f) => f.home_team).filter(Boolean))].sort((a, b) =>
      a.localeCompare(b)
    );
  }, [fixtures]);

  const awayTeamOptions = useMemo(() => {
    return [
      ...new Set(
        fixtures
          .filter(
            (f) => !homeTeam || normaliseTeamName(f.home_team) === normaliseTeamName(homeTeam)
          )
          .map((f) => f.away_team)
          .filter(Boolean)
      ),
    ].sort((a, b) => a.localeCompare(b));
  }, [fixtures, homeTeam]);

  const selectedFixture = useMemo(() => {
    return (
      fixtures.find((f) => sameFixture(f.home_team, f.away_team, homeTeam, awayTeam)) ||
      completedMatches.find((f) => sameFixture(f.home_team, f.away_team, homeTeam, awayTeam)) ||
      null
    );
  }, [fixtures, completedMatches, homeTeam, awayTeam]);

  const overviewLeader = standings[0] || null;
  const currentLeagueLabel = getLeagueLabel(league);

  const selectedTeamInsight = useMemo(() => {
    if (!selectedTeam) return null;

    return {
      standing: getTeamStanding(standings, selectedTeam),
      lastFive: getTeamLastFive(completedMatches, selectedTeam),
      xgSummary: getTeamXgSummary(completedMatches, selectedTeam),
    };
  }, [selectedTeam, standings, completedMatches]);

  const expertOpinion = useMemo(() => {
    if (!result || result.match_status === "played") return "";

    const predictionText =
      result.pred_label ||
      getPredictionLabel(result.pred, result.home_team, result.away_team);

    let text = `The system currently leans towards ${predictionText}. `;

    if (result.pred === "H") {
      text += `${result.home_team} appear stronger in this matchup, with home advantage adding support to the prediction. `;
    } else if (result.pred === "A") {
      text += `${result.away_team} look capable of getting a result away from home, which suggests a real performance edge. `;
    } else {
      text += `The two sides look closely matched, so the draw remains a realistic outcome. `;
    }

    if (result.confidence) {
      text += `Overall confidence is ${String(result.confidence).toLowerCase()}. `;
    }

    if (Array.isArray(result.key_factors) && result.key_factors.length > 0) {
      text += `Important signals include ${result.key_factors.slice(0, 2).join(" ")}`;
    }

    return text.trim();
  }, [result]);

  const derivedKeyFactors = useMemo(() => {
    if (!result || result.match_status === "played") return [];
    if (Array.isArray(result.key_factors) && result.key_factors.length > 0) {
      return result.key_factors;
    }

    const probs = result.probs || {};
    const h = Number(probs.H || 0);
    const d = Number(probs.D || 0);
    const a = Number(probs.A || 0);
    const top = Math.max(h, d, a);
    const factors = [];

    if (top > 0) {
      factors.push(`Highest probability outcome: ${(top * 100).toFixed(1)}%.`);
    }

    if (result.confidence) {
      factors.push(`Confidence level: ${String(result.confidence).toLowerCase()}.`);
    }

    if (result.pred === "H") {
      factors.push(`${result.home_team} are rated as the stronger side for this fixture.`);
    } else if (result.pred === "A") {
      factors.push(`${result.away_team} are rated as the stronger side for this fixture.`);
    } else {
      factors.push(`The probability split is tight enough to keep a draw firmly in play.`);
    }

    if (result.explanation) {
      factors.push(result.explanation);
    }

    return factors.slice(0, 4);
  }, [result]);

  const topScorer = topPlayers[0] || null;
  const maxAssists = topPlayers.length
    ? Math.max(...topPlayers.map((p) => Number(p.assists || 0)))
    : null;

  return (
    <div className="ls-app">
      <style>{`
        :root {
          color-scheme: dark;
        }

        * {
          box-sizing: border-box;
        }

        body {
          margin: 0;
          font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
          background:
            radial-gradient(circle at top, rgba(28, 199, 95, 0.18), transparent 28%),
            linear-gradient(180deg, #07110d 0%, #0a1712 38%, #0d1f17 100%);
          color: #edf6ef;
        }

        #root {
          min-height: 100vh;
        }

        .ls-app {
          min-height: 100vh;
          color: #edf6ef;
        }

        .ls-shell {
          max-width: 1380px;
          margin: 0 auto;
          padding: 20px;
        }

        .topbar {
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 16px;
          margin-bottom: 18px;
          padding: 16px 18px;
          border-radius: 18px;
          background: rgba(10, 22, 17, 0.86);
          border: 1px solid rgba(64, 109, 82, 0.45);
          box-shadow: 0 10px 35px rgba(0, 0, 0, 0.22);
          backdrop-filter: blur(10px);
        }

        .brand-wrap {
          display: flex;
          align-items: center;
          gap: 14px;
        }

        .brand-badge {
          width: 52px;
          height: 52px;
          display: grid;
          place-items: center;
          border-radius: 16px;
          background: linear-gradient(135deg, #16c05e 0%, #0d7f3b 100%);
          color: white;
          font-size: 22px;
          font-weight: 800;
          box-shadow: 0 8px 24px rgba(22, 192, 94, 0.28);
        }

        .brand-text h1 {
          margin: 0;
          font-size: 24px;
          line-height: 1.1;
          letter-spacing: -0.02em;
        }

        .brand-text p {
          margin: 4px 0 0;
          color: #a7b9ad;
          font-size: 13px;
        }

        .topbar-right {
          display: flex;
          align-items: center;
          gap: 12px;
          flex-wrap: wrap;
          min-width: 320px;
        }

        .league-select-label {
          display: inline-flex;
          align-items: center;
          gap: 10px;
          color: #dff1e5;
          font-weight: 800;
          font-size: 14px;
          padding: 0 4px;
        }

        .league-inline-title {
          display: inline-flex;
          align-items: center;
          gap: 10px;
        }

        .league-select {
          width: 100%;
          border-radius: 14px;
          border: 1px solid rgba(75, 115, 89, 0.46);
          background: rgba(12, 24, 18, 0.96);
          color: #edf6ef;
          padding: 13px 14px;
          outline: none;
          font-size: 14px;
        }

        .hero {
          display: grid;
          grid-template-columns: 1.5fr 0.9fr;
          gap: 18px;
          margin-bottom: 18px;
        }

        .hero-main,
        .hero-side,
        .panel,
        .table-panel,
        .standings-panel,
        .prediction-panel {
          background: rgba(10, 22, 17, 0.88);
          border: 1px solid rgba(64, 109, 82, 0.45);
          border-radius: 22px;
          box-shadow: 0 14px 36px rgba(0, 0, 0, 0.22);
          backdrop-filter: blur(10px);
        }

        .hero-main {
          padding: 28px;
          position: relative;
          overflow: hidden;
        }

        .hero-main::after {
          content: "";
          position: absolute;
          inset: auto -10% -40% auto;
          width: 300px;
          height: 300px;
          border-radius: 999px;
          background: radial-gradient(circle, rgba(22, 192, 94, 0.18), transparent 68%);
          pointer-events: none;
        }

        .hero-chip {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          padding: 8px 12px;
          border-radius: 999px;
          background: rgba(22, 45, 33, 0.95);
          border: 1px solid rgba(76, 135, 99, 0.42);
          color: #ccefd8;
          font-size: 12px;
          font-weight: 800;
          letter-spacing: 0.04em;
          text-transform: uppercase;
          margin-bottom: 16px;
        }

        .hero-main h2 {
          margin: 0;
          font-size: 42px;
          line-height: 1.05;
          letter-spacing: -0.04em;
          max-width: 780px;
        }

        .hero-main p {
          margin: 14px 0 0;
          max-width: 760px;
          color: #afc0b5;
          line-height: 1.7;
          font-size: 15px;
        }

        .hero-stat-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 12px;
          margin-top: 24px;
        }

        .hero-stat {
          padding: 16px;
          border-radius: 16px;
          background: rgba(16, 32, 24, 0.95);
          border: 1px solid rgba(71, 111, 85, 0.42);
        }

        .hero-stat span {
          display: block;
          color: #8ea296;
          font-size: 12px;
          margin-bottom: 6px;
        }

        .hero-stat strong {
          font-size: 24px;
          letter-spacing: -0.02em;
        }

        .hero-side {
          padding: 20px;
          display: flex;
          flex-direction: column;
          gap: 14px;
        }

        .mini-heading {
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 12px;
          margin-bottom: 16px;
        }

        .mini-heading h3 {
          margin: 0;
          font-size: 18px;
        }

        .mini-heading span {
          color: #91a698;
          font-size: 12px;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.04em;
        }

        .leader-card {
          padding: 16px;
          border-radius: 18px;
          background: linear-gradient(180deg, rgba(19, 54, 33, 0.95), rgba(13, 34, 23, 0.95));
          border: 1px solid rgba(52, 139, 87, 0.45);
        }

        .leader-top {
          display: flex;
          justify-content: space-between;
          gap: 10px;
          align-items: center;
        }

        .leader-top .rank {
          width: 42px;
          height: 42px;
          border-radius: 12px;
          display: grid;
          place-items: center;
          background: linear-gradient(135deg, #1fd06a, #118244);
          font-weight: 900;
          color: white;
        }

        .leader-team {
          flex: 1;
        }

        .leader-team h4 {
          margin: 0;
          font-size: 18px;
        }

        .leader-team p {
          margin: 4px 0 0;
          color: #aac0b1;
          font-size: 13px;
        }

        .leader-points {
          text-align: right;
        }

        .leader-points strong {
          display: block;
          font-size: 22px;
        }

        .leader-points span {
          color: #9ab0a1;
          font-size: 12px;
        }

        .side-stat-card {
          padding: 16px;
          border-radius: 18px;
          background: rgba(14, 28, 20, 0.96);
          border: 1px solid rgba(66, 106, 80, 0.42);
        }

        .side-stat-card .label {
          color: #8ea296;
          font-size: 12px;
          font-weight: 800;
          text-transform: uppercase;
          letter-spacing: 0.05em;
          margin-bottom: 8px;
        }

        .side-stat-card .value {
          font-size: 22px;
          font-weight: 900;
          letter-spacing: -0.02em;
        }

        .tabs {
          display: flex;
          gap: 10px;
          flex-wrap: wrap;
          margin-bottom: 18px;
        }

        .tab-btn {
          border: 1px solid rgba(72, 110, 85, 0.45);
          background: rgba(10, 22, 17, 0.84);
          color: #dce9df;
          padding: 11px 16px;
          border-radius: 14px;
          font-weight: 800;
          cursor: pointer;
          transition: 0.2s ease;
        }

        .tab-btn:hover {
          transform: translateY(-1px);
          border-color: rgba(95, 160, 118, 0.6);
        }

        .tab-btn.active {
          background: linear-gradient(135deg, #16c05e 0%, #0c7d3b 100%);
          border-color: rgba(31, 208, 106, 0.6);
          color: white;
          box-shadow: 0 10px 22px rgba(22, 192, 94, 0.22);
        }

        .section-title {
          margin-bottom: 16px;
        }

        .section-eyebrow {
          color: #7fd9a0;
          font-size: 12px;
          font-weight: 800;
          text-transform: uppercase;
          letter-spacing: 0.08em;
          margin-bottom: 6px;
        }

        .section-title h2 {
          margin: 0;
          font-size: 24px;
          letter-spacing: -0.03em;
        }

        .section-title p {
          margin: 8px 0 0;
          color: #a6b7ac;
          line-height: 1.6;
          font-size: 14px;
        }

        .dashboard-grid,
        .predict-grid,
        .prediction-grid,
        .fixtures-grid,
        .table-grid {
          display: grid;
          gap: 18px;
        }

        .dashboard-grid {
          grid-template-columns: 1.12fr 0.88fr;
        }

        .predict-grid,
        .prediction-grid,
        .table-grid {
          grid-template-columns: 1fr 1fr;
        }

        .panel,
        .standings-panel,
        .table-panel,
        .prediction-panel {
          padding: 20px;
        }

        .info-banner {
          margin-bottom: 16px;
          padding: 14px 16px;
          border-radius: 16px;
          background: rgba(58, 19, 19, 0.88);
          border: 1px solid rgba(185, 81, 81, 0.45);
          color: #ffd7d7;
          line-height: 1.6;
        }

        .subtle-banner {
          margin-bottom: 16px;
          padding: 13px 15px;
          border-radius: 16px;
          background: rgba(18, 35, 25, 0.9);
          border: 1px solid rgba(68, 114, 84, 0.4);
          color: #a6baae;
          line-height: 1.6;
        }

        .score-strip {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 12px;
        }

        .score-box {
          padding: 16px;
          border-radius: 16px;
          background: rgba(16, 30, 23, 0.96);
          border: 1px solid rgba(70, 109, 83, 0.4);
        }

        .score-box span {
          display: block;
          font-size: 12px;
          color: #8ca095;
          margin-bottom: 6px;
        }

        .score-box strong {
          font-size: 21px;
        }

        .field-grid {
          display: grid;
          gap: 14px;
          grid-template-columns: 1fr 1fr;
          margin-bottom: 16px;
        }

        .field label {
          display: block;
          font-size: 13px;
          font-weight: 700;
          margin-bottom: 8px;
          color: #dce9df;
        }

        .select {
          width: 100%;
          border-radius: 14px;
          border: 1px solid rgba(75, 115, 89, 0.46);
          background: rgba(12, 24, 18, 0.96);
          color: #edf6ef;
          padding: 13px 14px;
          outline: none;
          font-size: 14px;
        }

        .match-focus {
          margin: 14px 0 16px;
          padding: 18px;
          border-radius: 18px;
          background: linear-gradient(180deg, rgba(13, 34, 23, 0.95), rgba(9, 24, 16, 0.95));
          border: 1px solid rgba(70, 124, 90, 0.46);
        }

        .match-focus .label {
          color: #8ca095;
          font-size: 12px;
          font-weight: 800;
          text-transform: uppercase;
          letter-spacing: 0.05em;
          margin-bottom: 8px;
        }

        .match-focus .fixture-line {
          font-size: 24px;
          font-weight: 900;
          letter-spacing: -0.03em;
        }

        .match-focus .fixture-date {
          margin-top: 8px;
          color: #a8baaf;
          font-size: 14px;
        }

        .primary-btn,
        .secondary-btn {
          border: none;
          border-radius: 14px;
          padding: 13px 16px;
          font-weight: 800;
          cursor: pointer;
          transition: 0.2s ease;
          font-size: 14px;
        }

        .primary-btn {
          width: 100%;
          color: white;
          background: linear-gradient(135deg, #16c05e 0%, #0c7d3b 100%);
          box-shadow: 0 10px 24px rgba(22, 192, 94, 0.22);
        }

        .primary-btn:disabled {
          opacity: 0.6;
          cursor: not-allowed;
        }

        .secondary-btn {
          background: rgba(17, 31, 23, 0.96);
          color: #eaf5ed;
          border: 1px solid rgba(76, 115, 89, 0.45);
        }

        .fixture-list,
        .fixtures-grid-cards {
          display: grid;
          gap: 12px;
        }

        .fixtures-grid-cards {
          grid-template-columns: repeat(3, minmax(0, 1fr));
        }

        .match-card {
          width: 100%;
          text-align: left;
          padding: 16px;
          border-radius: 18px;
          background:
            linear-gradient(180deg, rgba(17, 31, 23, 0.98), rgba(11, 23, 17, 0.98));
          border: 1px solid rgba(68, 108, 82, 0.43);
          color: #edf6ef;
          cursor: pointer;
          transition: 0.2s ease;
        }

        .match-card:hover {
          transform: translateY(-2px);
          border-color: rgba(99, 171, 125, 0.62);
        }

        .match-topline {
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 8px;
          margin-bottom: 12px;
        }

        .match-topline .league-tag {
          font-size: 11px;
          font-weight: 800;
          padding: 6px 10px;
          border-radius: 999px;
          background: rgba(21, 59, 35, 0.95);
          color: #baf1cb;
          border: 1px solid rgba(77, 145, 100, 0.35);
        }

        .match-topline .match-time {
          color: #8ea296;
          font-size: 12px;
          font-weight: 700;
        }

        .teams-stack {
          display: grid;
          gap: 8px;
        }

        .team-row {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 12px;
          padding: 10px 12px;
          border-radius: 14px;
          background: rgba(13, 26, 19, 0.88);
        }

        .team-row strong {
          font-size: 15px;
        }

        .team-row span {
          color: #7fd9a0;
          font-size: 12px;
          font-weight: 800;
        }

        .prediction-summary {
          display: grid;
          gap: 12px;
        }

        .summary-pill-row {
          display: flex;
          gap: 10px;
          flex-wrap: wrap;
        }

        .summary-pill {
          padding: 10px 13px;
          border-radius: 999px;
          background: rgba(15, 31, 22, 0.95);
          border: 1px solid rgba(76, 114, 89, 0.4);
          color: #e7f4ea;
          font-weight: 700;
          font-size: 13px;
        }

        .summary-pill.pred {
          background: rgba(22, 83, 42, 0.95);
          border-color: rgba(55, 180, 100, 0.45);
        }

        .confidence-high {
          color: #81f3a8;
        }

        .confidence-medium {
          color: #ffd177;
        }

        .confidence-low {
          color: #ffb0a8;
        }

        .prob-row {
          margin-bottom: 16px;
        }

        .prob-row-top {
          display: flex;
          justify-content: space-between;
          gap: 10px;
          margin-bottom: 7px;
          font-size: 14px;
          color: #dce9df;
        }

        .prob-track {
          width: 100%;
          height: 12px;
          border-radius: 999px;
          background: rgba(36, 53, 43, 0.95);
          overflow: hidden;
          border: 1px solid rgba(64, 95, 75, 0.4);
        }

        .prob-fill {
          height: 100%;
          border-radius: 999px;
          background: linear-gradient(90deg, #1fd06a 0%, #2eea7c 100%);
        }

        .text-card {
          padding: 16px;
          border-radius: 16px;
          background: rgba(15, 28, 21, 0.95);
          border: 1px solid rgba(68, 105, 81, 0.4);
          color: #d7e4db;
          line-height: 1.7;
        }

        .factor-list {
          display: grid;
          gap: 10px;
          margin-top: 12px;
        }

        .factor-item {
          padding: 13px 14px;
          border-radius: 14px;
          background: rgba(14, 28, 20, 0.96);
          border: 1px solid rgba(69, 108, 82, 0.42);
          color: #d9e8de;
        }

        .table-wrap {
          overflow-x: auto;
          border-radius: 16px;
          border: 1px solid rgba(70, 109, 83, 0.42);
        }

        table {
          width: 100%;
          border-collapse: collapse;
          min-width: 740px;
          background: rgba(12, 23, 18, 0.96);
        }

        thead th {
          text-align: left;
          padding: 14px 12px;
          font-size: 12px;
          color: #8ea396;
          text-transform: uppercase;
          letter-spacing: 0.06em;
          background: rgba(15, 29, 21, 0.98);
          border-bottom: 1px solid rgba(67, 99, 76, 0.45);
        }

        tbody td {
          padding: 14px 12px;
          border-bottom: 1px solid rgba(42, 63, 49, 0.62);
          font-size: 14px;
        }

        tbody tr:hover {
          background: rgba(18, 33, 25, 0.9);
        }

        .pos-cell {
          font-weight: 900;
          color: #7fe1a0;
        }

        .team-cell {
          font-weight: 800;
          color: #edf6ef;
        }

        .pts-cell {
          font-weight: 900;
          color: #9cf5ba;
        }

        .empty-state {
          padding: 26px 16px;
          text-align: center;
          border-radius: 18px;
          background: rgba(15, 29, 21, 0.96);
          border: 1px solid rgba(67, 104, 79, 0.4);
          color: #9fb2a6;
          line-height: 1.7;
        }

        .team-link-btn {
          padding: 0;
          background: transparent;
          border: none;
          color: #edf6ef;
          font-weight: 800;
          font-size: inherit;
          cursor: pointer;
          text-align: left;
        }

        .team-link-btn:hover {
          color: #8ef0b4;
        }

        .team-logo,
        .team-logo-fallback {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          border-radius: 50%;
          object-fit: contain;
          flex-shrink: 0;
          background: rgba(255, 255, 255, 0.96);
          box-shadow: 0 4px 10px rgba(0, 0, 0, 0.18);
        }

        .team-logo-fallback {
          color: #0d7f3b;
          font-size: 12px;
          font-weight: 900;
        }

        .league-logo-chip {
          display: inline-flex;
          align-items: center;
          gap: 10px;
        }

        .team-link-content {
          display: inline-flex;
          align-items: center;
          gap: 8px;
        }

        .simulation-panel {
          margin-top: 18px;
          padding: 18px;
          border-radius: 18px;
          background: rgba(14, 28, 20, 0.96);
          border: 1px solid rgba(69, 108, 82, 0.42);
        }

        .simulation-head {
          display: flex;
          justify-content: space-between;
          gap: 12px;
          align-items: center;
          margin-bottom: 14px;
          flex-wrap: wrap;
        }

        .simulation-eyebrow {
          color: #7fd9a0;
          font-size: 12px;
          font-weight: 800;
          text-transform: uppercase;
          letter-spacing: 0.08em;
          margin-bottom: 6px;
        }

        .simulation-head h3 {
          margin: 0;
          font-size: 18px;
          letter-spacing: -0.02em;
        }

        .simulation-badge {
          padding: 8px 12px;
          border-radius: 999px;
          background: rgba(22, 83, 42, 0.95);
          border: 1px solid rgba(55, 180, 100, 0.45);
          font-size: 12px;
          font-weight: 800;
          color: #dff5e6;
        }

        .simulation-grid {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 12px;
        }

        .simulation-card {
          padding: 14px;
          border-radius: 16px;
          background: rgba(12, 24, 18, 0.96);
          border: 1px solid rgba(67, 104, 79, 0.4);
        }

        .simulation-row-top {
          display: flex;
          justify-content: space-between;
          gap: 10px;
          margin-bottom: 8px;
          color: #e9f4ec;
        }

        .simulation-count {
          color: #9fb2a6;
          font-size: 13px;
          margin-bottom: 10px;
        }

        .simulation-track {
          width: 100%;
          height: 10px;
          border-radius: 999px;
          background: rgba(36, 53, 43, 0.95);
          overflow: hidden;
          border: 1px solid rgba(64, 95, 75, 0.4);
        }

        .simulation-fill {
          height: 100%;
          border-radius: 999px;
          background: linear-gradient(90deg, #1fd06a 0%, #2eea7c 100%);
        }

        .scoreline-panel {
          margin-top: 16px;
          padding-top: 14px;
          border-top: 1px solid rgba(67, 104, 79, 0.4);
        }

        .scoreline-title {
          font-size: 13px;
          font-weight: 800;
          color: #dff1e5;
          margin-bottom: 10px;
          text-transform: uppercase;
          letter-spacing: 0.05em;
        }

        .scoreline-list {
          display: flex;
          gap: 10px;
          flex-wrap: wrap;
        }

        .scoreline-chip {
          display: inline-flex;
          align-items: center;
          gap: 10px;
          padding: 10px 12px;
          border-radius: 999px;
          background: rgba(12, 24, 18, 0.96);
          border: 1px solid rgba(67, 104, 79, 0.4);
          color: #edf6ef;
        }

        @media (max-width: 1100px) {
          .hero,
          .dashboard-grid,
          .predict-grid,
          .prediction-grid,
          .table-grid {
            grid-template-columns: 1fr;
          }

          .fixtures-grid-cards {
            grid-template-columns: 1fr 1fr;
          }
        }

        @media (max-width: 760px) {
          .ls-shell {
            padding: 14px;
          }

          .topbar {
            flex-direction: column;
            align-items: flex-start;
          }

          .topbar-right {
            width: 100%;
          }

          .field-grid,
          .hero-stat-grid,
          .score-strip,
          .fixtures-grid-cards,
          .simulation-grid {
            grid-template-columns: 1fr;
          }

          .hero-main h2 {
            font-size: 30px;
          }
        }
      `}</style>

      <div className="ls-shell">
        <header className="topbar">
          <div className="brand-wrap">
            <div className="brand-badge">⚽</div>
            <div className="brand-text">
              <h1>AI Football Match Analyst</h1>
              <p>Premier League and La Liga prediction dashboard</p>
            </div>
          </div>

          <div className="topbar-right">
            <div className="league-select-label">
              <TeamLogo src={leagueLogo} alt={currentLeagueLabel} size={20} />
              {currentLeagueLabel}
            </div>
            <select
              className="league-select"
              value={league}
              onChange={(e) => setLeague(e.target.value)}
            >
              <option value="EPL">Premier League</option>
              <option value="LaLiga">La Liga</option>
            </select>
          </div>
        </header>

        <section className="hero">
          <div className="hero-main">
            <div className="hero-chip">Final Year Project · Football Analytics</div>
            <h2>Livescore-style football dashboard with smarter, cleaner match predictions.</h2>
            <p>
              Browse fixtures, inspect league standings, generate readable predictions,
              and click any team to explore recent form, position, and xG context.
            </p>

            <div className="hero-stat-grid">
              <div className="hero-stat">
                <span>League</span>
                <strong className="league-inline-title">
                  <TeamLogo src={leagueLogo} alt={currentLeagueLabel} size={24} />
                  {currentLeagueLabel}
                </strong>
              </div>
              <div className="hero-stat">
                <span>Season</span>
                <strong>{ACTIVE_SEASON}</strong>
              </div>
            </div>
          </div>

          <div className="hero-side">
            <div>
              <div className="mini-heading">
                <h3 className="league-logo-chip">
                  <TeamLogo src={leagueLogo} alt={currentLeagueLabel} size={22} />
                  League Leader
                </h3>
                <span>Table Snapshot</span>
              </div>

              {loadingStandings ? (
                <div className="empty-state">Loading standings...</div>
              ) : overviewLeader ? (
                <div className="leader-card">
                  <div className="leader-top">
                    <div className="rank">#{overviewLeader.pos}</div>
                    <div className="leader-team">
                      <h4>
                        <TeamButton
                          team={overviewLeader.team}
                          onClick={handleTeamSelect}
                          logoUrl={getTeamLogo(teamLogos, overviewLeader.team)}
                        />
                      </h4>
                      <p>
                        P {overviewLeader.played} · GD {overviewLeader.gd}
                      </p>
                    </div>
                    <div className="leader-points">
                      <strong>{overviewLeader.pts}</strong>
                      <span>points</span>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="empty-state">No standings available.</div>
              )}
            </div>

            <div className="side-stat-card">
              <div className="label">Prediction Focus</div>
              <div className="value">Win · Draw · Loss</div>
            </div>
          </div>
        </section>

        <nav className="tabs">
          <button
            className={`tab-btn ${activeTab === "dashboard" ? "active" : ""}`}
            onClick={() => openTab("dashboard", setActiveTab, setError, setFixturesInfo)}
          >
            Dashboard
          </button>
          <button
            className={`tab-btn ${activeTab === "predict" ? "active" : ""}`}
            onClick={() => openTab("predict", setActiveTab, setError, setFixturesInfo)}
          >
            Predict
          </button>
          <button
            className={`tab-btn ${activeTab === "fixtures" ? "active" : ""}`}
            onClick={() => openTab("fixtures", setActiveTab, setError, setFixturesInfo)}
          >
            Fixtures
          </button>
          <button
            className={`tab-btn ${activeTab === "table" ? "active" : ""}`}
            onClick={() => openTab("table", setActiveTab, setError, setFixturesInfo)}
          >
            League Table
          </button>
          <button
            className={`tab-btn ${activeTab === "prediction" ? "active" : ""}`}
            onClick={() => openTab("prediction", setActiveTab, setError, setFixturesInfo)}
          >
            Prediction Output
          </button>
          <button
            className={`tab-btn ${activeTab === "stats" ? "active" : ""}`}
            onClick={() => openTab("stats", setActiveTab, setError, setFixturesInfo)}
          >
            Statistics
          </button>
        </nav>

        {activeTab === "dashboard" && selectedTeamInsight && (
          <section style={{ marginBottom: 18 }}>
            <div className="panel">
              <SectionTitle
                eyebrow="Team Insight"
                title={selectedTeam}
                subtitle="Recent form, league position, and xG snapshot."
              />

              <div className="score-strip" style={{ marginBottom: 16 }}>
                <div className="score-box">
                  <span>League Position</span>
                  <strong>
                    {selectedTeamInsight.standing
                      ? `#${selectedTeamInsight.standing.pos}`
                      : "N/A"}
                  </strong>
                </div>
                <div className="score-box">
                  <span>Points</span>
                  <strong>{selectedTeamInsight.standing?.pts ?? "N/A"}</strong>
                </div>
                <div className="score-box">
                  <span>Goal Difference</span>
                  <strong>{selectedTeamInsight.standing?.gd ?? "N/A"}</strong>
                </div>
              </div>

              <div className="text-card" style={{ marginBottom: 16 }}>
                <strong>Last 5 Form</strong>
                <div
                  style={{
                    marginTop: 12,
                    display: "flex",
                    gap: 8,
                    flexWrap: "wrap",
                  }}
                >
                  {selectedTeamInsight.lastFive.length === 0 ? (
                    <span>No recent completed matches found.</span>
                  ) : (
                    selectedTeamInsight.lastFive.map((match, idx) => {
                      const code = match.team_view?.code || "-";
                      const bg =
                        code === "W"
                          ? "rgba(22, 83, 42, 0.95)"
                          : code === "L"
                            ? "rgba(90, 28, 28, 0.95)"
                            : "rgba(82, 72, 19, 0.95)";

                      return (
                        <span
                          key={`${code}-${idx}`}
                          style={{
                            padding: "8px 12px",
                            borderRadius: 999,
                            background: bg,
                            fontWeight: 800,
                          }}
                        >
                          {code}
                        </span>
                      );
                    })
                  )}
                </div>
              </div>

              <div className="table-wrap" style={{ marginBottom: 16 }}>
                <table>
                  <thead>
                    <tr>
                      <th>Date</th>
                      <th>Match</th>
                      <th>Result</th>
                    </tr>
                  </thead>
                  <tbody>
                    {selectedTeamInsight.lastFive.map((match, idx) => (
                      <tr
                        key={`${match.home_team}-${match.away_team}-${match.date || idx}`}
                      >
                        <td>{formatShortDate(match.date)}</td>
                        <td>
                          <TeamButton team={match.home_team} onClick={handleTeamSelect} logoUrl={getTeamLogo(teamLogos, match.home_team)} />{" "}
                          {match.home_goals} - {match.away_goals}{" "}
                          <TeamButton team={match.away_team} onClick={handleTeamSelect} logoUrl={getTeamLogo(teamLogos, match.away_team)} />
                        </td>
                        <td>{match.team_view?.label || "-"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="text-card">
                <strong>xG Snapshot</strong>
                <div style={{ marginTop: 10 }}>
                  {selectedTeamInsight.xgSummary.available ? (
                    <>
                      Avg xG For: {selectedTeamInsight.xgSummary.avgXgFor.toFixed(2)}
                      <br />
                      Avg xG Against: {" "}
                      {selectedTeamInsight.xgSummary.avgXgAgainst.toFixed(2)}
                      <br />
                      Matches Used: {selectedTeamInsight.xgSummary.matchesUsed}
                    </>
                  ) : (
                    <>xG is not available from the current completed match payload yet.</>
                  )}
                </div>
              </div>
            </div>
          </section>
        )}

        {activeTab === "dashboard" && (
          <>
            {error ? <div className="info-banner">{error}</div> : null}
            {fixturesInfo ? <div className="subtle-banner">{fixturesInfo}</div> : null}
            <section className="dashboard-grid">
              <div className="panel">
                <SectionTitle
                  eyebrow="Match Centre"
                  title="Upcoming Fixtures Spotlight"
                  subtitle="Quick access to selected upcoming matches."
                />

                {loadingFixtures ? (
                  <div className="empty-state">Loading fixtures...</div>
                ) : spotlightFixtures.length === 0 ? (
                  <div className="empty-state">No remaining fixtures found.</div>
                ) : (
                  <div className="fixture-list">
                    {spotlightFixtures.map((fixture, idx) => (
                      <button
                        key={`${fixture.home_team}-${fixture.away_team}-${fixture.date || idx}`}
                        className="match-card"
                        onClick={() => handleQuickFixturePrediction(fixture)}
                      >
                        <div className="match-topline">
                          <span className="league-tag">
                            <span className="league-logo-chip">
                              <TeamLogo src={leagueLogo} alt={currentLeagueLabel} size={18} />
                              <span>{currentLeagueLabel}</span>
                            </span>
                          </span>
                          <span className="match-time">{formatDate(fixture.date)}</span>
                        </div>

                        <div className="teams-stack">
                          <div className="team-row">
                            <strong>
                              <TeamButton team={fixture.home_team} onClick={handleTeamSelect} logoUrl={getTeamLogo(teamLogos, fixture.home_team)} />
                            </strong>
                            <span>HOME</span>
                          </div>
                          <div className="team-row">
                            <strong>
                              <TeamButton team={fixture.away_team} onClick={handleTeamSelect} logoUrl={getTeamLogo(teamLogos, fixture.away_team)} />
                            </strong>
                            <span>AWAY</span>
                          </div>
                        </div>
                      </button>
                    ))}
                  </div>
                )}
              </div>

              <div className="panel">
                <SectionTitle
                  eyebrow="Table Snapshot"
                  title="Top 6 Standings"
                  subtitle="Current top teams in the selected league."
                />

                {loadingStandings ? (
                  <div className="empty-state">Loading table...</div>
                ) : standings.length === 0 ? (
                  <div className="empty-state">No standings available.</div>
                ) : (
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Pos</th>
                          <th>Team</th>
                          <th>P</th>
                          <th>GD</th>
                          <th>Pts</th>
                        </tr>
                      </thead>
                      <tbody>
                        {standings.slice(0, 6).map((row) => (
                          <tr key={`${row.pos}-${row.team}`}>
                            <td className="pos-cell">{row.pos}</td>
                            <td className="team-cell">
                              <TeamButton team={row.team} onClick={handleTeamSelect} logoUrl={row.logo || getTeamLogo(teamLogos, row.team)} />
                            </td>
                            <td>{row.played}</td>
                            <td>{row.gd}</td>
                            <td className="pts-cell">{row.pts}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </section>
          </>
        )}

        {activeTab === "predict" && (
          <>
            {error ? <div className="info-banner">{error}</div> : null}
            {fixturesInfo ? <div className="subtle-banner">{fixturesInfo}</div> : null}
            <section className="predict-grid">
              <div className="panel">
                <SectionTitle
                  eyebrow="Prediction Builder"
                  title="Select a Fixture"
                  subtitle="Choose a match from the current league and generate the prediction."
                />

                <div className="field-grid">
                  <div className="field">
                    <label>Home Team</label>
                    <select
                      className="select"
                      value={homeTeam}
                      onChange={(e) => {
                        setHomeTeam(e.target.value);
                        setResult(null);
                        setError("");
                      }}
                      disabled={loadingFixtures}
                    >
                      <option value="">Select home team</option>
                      {homeTeamOptions.map((team) => (
                        <option key={`home-${team}`} value={team}>
                          {team}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="field">
                    <label>Away Team</label>
                    <select
                      className="select"
                      value={awayTeam}
                      onChange={(e) => {
                        setAwayTeam(e.target.value);
                        setResult(null);
                        setError("");
                      }}
                      disabled={loadingFixtures}
                    >
                      <option value="">Select away team</option>
                      {awayTeamOptions.map((team) => (
                        <option key={`away-${team}`} value={team}>
                          {team}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div className="match-focus">
                  <div className="label">Selected Match</div>
                  {homeTeam && awayTeam ? (
                    <>
                      <div className="fixture-line">
                        <TeamButton team={homeTeam} onClick={handleTeamSelect} logoUrl={getTeamLogo(teamLogos, homeTeam)} /> vs{" "}
                        <TeamButton team={awayTeam} onClick={handleTeamSelect} logoUrl={getTeamLogo(teamLogos, awayTeam)} />
                      </div>
                      <div className="fixture-date">
                        {selectedFixture?.date
                          ? formatDate(selectedFixture.date)
                          : "Fixture date unavailable"}
                      </div>
                    </>
                  ) : (
                    <div className="fixture-date">Choose a match to continue.</div>
                  )}
                </div>

                <button
                  className="primary-btn"
                  onClick={handlePredict}
                  disabled={loadingPrediction || loadingFixtures}
                >
                  {loadingPrediction ? "Generating Prediction..." : "Generate Prediction"}
                </button>
              </div>

              <div className="panel">
                <SectionTitle
                  eyebrow="Quick Picks"
                  title="Upcoming Matches"
                  subtitle="Select a fixture card to load it instantly."
                />

                {loadingFixtures ? (
                  <div className="empty-state">Loading fixtures...</div>
                ) : spotlightFixtures.length === 0 ? (
                  <div className="empty-state">No upcoming fixtures available.</div>
                ) : (
                  <div className="fixture-list">
                    {spotlightFixtures.map((fixture, idx) => (
                      <button
                        key={`${fixture.home_team}-${fixture.away_team}-quick-${fixture.date || idx}`}
                        className="match-card"
                        onClick={() => selectFixture(fixture)}
                      >
                        <div className="match-topline">
                          <span className="league-tag">
                            <span className="league-logo-chip">
                              <TeamLogo src={leagueLogo} alt={currentLeagueLabel} size={18} />
                              <span>{currentLeagueLabel}</span>
                            </span>
                          </span>
                          <span className="match-time">{formatDate(fixture.date)}</span>
                        </div>

                        <div className="teams-stack">
                          <div className="team-row">
                            <strong>
                              <TeamButton team={fixture.home_team} onClick={handleTeamSelect} logoUrl={getTeamLogo(teamLogos, fixture.home_team)} />
                            </strong>
                            <span>HOME</span>
                          </div>
                          <div className="team-row">
                            <strong>
                              <TeamButton team={fixture.away_team} onClick={handleTeamSelect} logoUrl={getTeamLogo(teamLogos, fixture.away_team)} />
                            </strong>
                            <span>AWAY</span>
                          </div>
                        </div>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </section>
          </>
        )}

        {activeTab === "fixtures" && (
          <>
            {error ? <div className="info-banner">{error}</div> : null}
            {fixturesInfo ? <div className="subtle-banner">{fixturesInfo}</div> : null}
            <section className="fixtures-grid">
              <div className="panel">
                <SectionTitle
                  eyebrow="Fixtures"
                  title="Upcoming Match List"
                  subtitle="A broader match view designed to feel more like a football scores app."
                />

                <div style={{ marginBottom: 16 }}>
                  <button className="secondary-btn" onClick={() => loadFixtures(league)}>
                    Refresh Fixtures
                  </button>
                </div>

                {loadingFixtures ? (
                  <div className="empty-state">Loading fixtures...</div>
                ) : fixtureGrid.length === 0 ? (
                  <div className="empty-state">No remaining fixtures returned by the backend.</div>
                ) : (
                  <div className="fixtures-grid-cards">
                    {fixtureGrid.map((fixture, idx) => (
                      <button
                        key={`${fixture.home_team}-${fixture.away_team}-grid-${fixture.date || idx}`}
                        className="match-card"
                        onClick={() => selectFixture(fixture)}
                      >
                        <div className="match-topline">
                          <span className="league-tag">
                            <span className="league-logo-chip">
                              <TeamLogo src={leagueLogo} alt={currentLeagueLabel} size={18} />
                              <span>{currentLeagueLabel}</span>
                            </span>
                          </span>
                          <span className="match-time">{formatDate(fixture.date)}</span>
                        </div>

                        <div className="teams-stack">
                          <div className="team-row">
                            <strong>
                              <TeamButton team={fixture.home_team} onClick={handleTeamSelect} logoUrl={getTeamLogo(teamLogos, fixture.home_team)} />
                            </strong>
                            <span>HOME</span>
                          </div>
                          <div className="team-row">
                            <strong>
                              <TeamButton team={fixture.away_team} onClick={handleTeamSelect} logoUrl={getTeamLogo(teamLogos, fixture.away_team)} />
                            </strong>
                            <span>AWAY</span>
                          </div>
                        </div>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </section>
          </>
        )}

        {activeTab === "table" && (
          <>
            {error ? <div className="info-banner">{error}</div> : null}
            <section className="table-grid">
              <div className="standings-panel">
                <SectionTitle
                  eyebrow="Standings"
                  title="League Table"
                  subtitle={`Current standings for ${currentLeagueLabel}.`}
                />

                {loadingStandings ? (
                  <div className="empty-state">Loading standings...</div>
                ) : standings.length === 0 ? (
                  <div className="empty-state">No standings available.</div>
                ) : (
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Pos</th>
                          <th>Team</th>
                          <th>P</th>
                          <th>W</th>
                          <th>D</th>
                          <th>L</th>
                          <th>GF</th>
                          <th>GA</th>
                          <th>GD</th>
                          <th>Pts</th>
                        </tr>
                      </thead>
                      <tbody>
                        {standings.map((row) => (
                          <tr key={`${row.pos}-${row.team}`}>
                            <td className="pos-cell">{row.pos}</td>
                            <td className="team-cell">
                              <TeamButton team={row.team} onClick={handleTeamSelect} logoUrl={row.logo || getTeamLogo(teamLogos, row.team)} />
                            </td>
                            <td>{row.played}</td>
                            <td>{row.won}</td>
                            <td>{row.draw}</td>
                            <td>{row.lost}</td>
                            <td>{row.gf}</td>
                            <td>{row.ga}</td>
                            <td>{row.gd}</td>
                            <td className="pts-cell">{row.pts}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              <div className="table-panel">
                <SectionTitle
                  eyebrow="Table Insight"
                  title={currentLeagueLabel + " Snapshot"}
                  subtitle="Quick league insight based on the current table."
                />

                {loadingStandings ? (
                  <div className="empty-state">Loading insight...</div>
                ) : standings.length === 0 ? (
                  <div className="empty-state">No standings data available.</div>
                ) : (
                  <div className="score-strip">
                    <div className="score-box">
                      <span>1st Place</span>
                      <strong>
                        <TeamButton
                          team={standings[0]?.team || "-"}
                          onClick={handleTeamSelect}
                          logoUrl={standings[0]?.logo || getTeamLogo(teamLogos, standings[0]?.team || "-")}
                        />
                      </strong>
                    </div>
                    <div className="score-box">
                      <span>Top Points</span>
                      <strong>{standings[0]?.pts ?? "-"}</strong>
                    </div>
                    <div className="score-box">
                      <span>Best GD</span>
                      <strong>
                        {standings.length
                          ? Math.max(...standings.map((r) => Number(r.gd || 0)))
                          : "-"}
                      </strong>
                    </div>
                  </div>
                )}

                <div style={{ marginTop: 16 }} className="text-card">
                  This panel highlights the current league leader and gives a quick summary of the table.
                </div>
              </div>
            </section>
          </>
        )}

        {activeTab === "prediction" && (
          <>
            {error ? <div className="info-banner">{error}</div> : null}
            <section className="prediction-grid">
              <div className="prediction-panel">
                <SectionTitle
                  eyebrow="Prediction Output"
                  title="Prediction Summary"
                  subtitle="Prediction result, confidence level, and outcome probabilities."
                />

                {!result ? (
                  <div className="empty-state">
                    Generate a prediction from the Predict tab to see the output here.
                  </div>
                ) : result.match_status === "played" ? (
                  <div className="prediction-summary">
                    <div className="summary-pill-row">
                      <div className="summary-pill pred">Played Match</div>
                      <div className="summary-pill">{result.actual_result_label}</div>
                      <div className="summary-pill">Season: {result.season}</div>
                    </div>

                    <div className="match-focus">
                      <div className="label">Final Result</div>
                      <div className="fixture-line">
                        <TeamButton team={result.home_team} onClick={handleTeamSelect} logoUrl={getTeamLogo(teamLogos, result.home_team)} />{" "}
                        {result.home_goals} - {result.away_goals}{" "}
                        <TeamButton team={result.away_team} onClick={handleTeamSelect} logoUrl={getTeamLogo(teamLogos, result.away_team)} />
                      </div>
                      <div className="fixture-date">
                        {result.match_date
                          ? formatDate(result.match_date)
                          : "Date unavailable"}
                      </div>
                    </div>

                    <div className="text-card">
                      <strong>Match Status</strong>
                      <div style={{ marginTop: 10 }}>
                        {result.message ||
                          "This match has already been played, so the real score is shown instead of a prediction."}
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="prediction-summary">
                    <div className="summary-pill-row">
                      <div className="summary-pill pred">
                        {result.pred_label ||
                          getPredictionLabel(result.pred, result.home_team, result.away_team)}
                      </div>
                      <div className="summary-pill">
                        Confidence:{" "}
                        <span className={getConfidenceClass(result.confidence)}>
                          {result.confidence || "Unknown"}
                        </span>
                      </div>
                    </div>

                    <div className="match-focus">
                      <div className="label">Fixture</div>
                      <div className="fixture-line">
                        <TeamButton team={result.home_team} onClick={handleTeamSelect} logoUrl={getTeamLogo(teamLogos, result.home_team)} /> vs{" "}
                        <TeamButton team={result.away_team} onClick={handleTeamSelect} logoUrl={getTeamLogo(teamLogos, result.away_team)} />
                      </div>
                      <div className="fixture-date">
                        {result.match_date ? formatDate(result.match_date) : result.league}
                      </div>
                    </div>

                    <ProbabilityBar label="Home Win" value={result.probs?.H} />
                    <ProbabilityBar label="Draw" value={result.probs?.D} />
                    <ProbabilityBar label="Away Win" value={result.probs?.A} />

                    <MonteCarloPanel data={result.monte_carlo} />

                    <div className="text-card">
                      <strong>Match Explanation</strong>
                      <div style={{ marginTop: 10 }}>{result.explanation}</div>
                    </div>
                  </div>
                )}
              </div>

              <div className="prediction-panel">
                <SectionTitle
                  eyebrow="Analyst View"
                  title="Expert Opinion"
                  subtitle="A readable football-style interpretation of the prediction output."
                />

                {!result ? (
                  <div className="empty-state">
                    No prediction available yet. Generate one from the Predict tab to see the analysis.
                  </div>
                ) : result.match_status === "played" ? (
                  <div className="text-card">
                    This fixture has already been completed, so the real result is shown instead of a new prediction.
                  </div>
                ) : (
                  <>
                    <div className="text-card">{expertOpinion}</div>

                    <div style={{ marginTop: 16 }}>
                      <div className="mini-heading" style={{ marginBottom: 10 }}>
                        <h3>Key Factors</h3>
                        <span>Explainability</span>
                      </div>

                      {derivedKeyFactors.length === 0 ? (
                        <div className="empty-state">No analytical notes available yet.</div>
                      ) : (
                        <div className="factor-list">
                          {derivedKeyFactors.map((factor, idx) => (
                            <div key={idx} className="factor-item">
                              {factor}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </>
                )}
              </div>
            </section>
          </>
        )}

        {activeTab === "stats" && (
          <>
            {error ? <div className="info-banner">{error}</div> : null}
            <section className="table-grid">
              <div className="standings-panel">
                <SectionTitle
                  eyebrow="League Statistics"
                  title="Top 10 Players"
                  subtitle="Current top scorers and assist contributors in the selected league."
                />

                {loadingStats ? (
                  <div className="empty-state">Loading player statistics...</div>
                ) : topPlayers.length === 0 ? (
                  <div className="empty-state">No player statistics available.</div>
                ) : (
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Rank</th>
                          <th>Player</th>
                          <th>Team</th>
                          <th>Goals</th>
                          <th>Assists</th>
                        </tr>
                      </thead>
                      <tbody>
                        {topPlayers.map((player, index) => (
                          <tr key={`${player.player}-${player.team}-${index}`}>
                            <td className="pos-cell">{index + 1}</td>
                            <td className="team-cell">{player.player}</td>
                            <td>
                              <span className="team-link-content">
                                <TeamLogo
                                  src={player.team_logo || getTeamLogo(teamLogos, player.team)}
                                  alt={player.team}
                                  size={20}
                                />
                                <span>{player.team}</span>
                              </span>
                            </td>
                            <td>{player.goals}</td>
                            <td>{player.assists}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              <div className="table-panel">
                <SectionTitle
                  eyebrow="Stats Insight"
                  title={`${currentLeagueLabel} Leaders`}
                  subtitle="Quick summary of the top attacking performers."
                />

                {loadingStats ? (
                  <div className="empty-state">Loading leaderboard...</div>
                ) : topPlayers.length === 0 ? (
                  <div className="empty-state">No stats data available.</div>
                ) : (
                  <>
                    <div className="score-strip">
                      <div className="score-box">
                        <span>Top Scorer</span>
                        <strong>{topScorer?.player ?? "-"}</strong>
                      </div>
                      <div className="score-box">
                        <span>Most Goals</span>
                        <strong>{topScorer?.goals ?? "-"}</strong>
                      </div>
                      <div className="score-box">
                        <span>Most Assists</span>
                        <strong>{maxAssists ?? "-"}</strong>
                      </div>
                    </div>

                    <div style={{ marginTop: 16 }} className="text-card">
                      <strong>Current spotlight</strong>
                      <div style={{ marginTop: 10 }}>
                        {topScorer?.player} is currently leading the attacking charts in {" "}
                        {currentLeagueLabel} with {topScorer?.goals} goals and {topScorer?.assists}{" "}
                        assists.
                      </div>
                    </div>
                  </>
                )}
              </div>
            </section>
          </>
        )}
      </div>
    </div>
  );
}

export default App;
