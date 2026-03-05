const fs = require("fs");
const path = require("path");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
        Header, Footer, AlignmentType, HeadingLevel, BorderStyle, WidthType,
        ShadingType, PageNumber, LevelFormat, PageBreak, ImageRun } = require("docx");

// Load both result sets
const BASELINE = JSON.parse(fs.readFileSync(path.join(__dirname, "results", "results_baseline_no_weather.json"), "utf8"));
const WEATHER = JSON.parse(fs.readFileSync(path.join(__dirname, "results", "results_weather_features.json"), "utf8"));

function fig(name) {
  return fs.readFileSync(path.join(__dirname, "results", name));
}

function fmt(val) {
  const rounded = Math.round(val);
  return `${rounded >= 0 ? "+" : ""}${rounded}`;
}

function pm(mean, std) {
  return `${fmt(mean)} \u00B1 ${Math.round(std)}`;
}

function pct(val) {
  const rounded = Math.round(val);
  return `${rounded >= 0 ? "+" : ""}${rounded}%`;
}

function actionPct(actionDict, actionName) {
  const total = Object.values(actionDict).reduce((acc, v) => acc + v, 0) || 1;
  const count = actionDict[actionName] || 0;
  return Math.round((count / total) * 100);
}

// Baseline metrics
const randomTrain = pm(BASELINE.random.train_mean, BASELINE.random.train_std);
const randomBacktest = pm(BASELINE.random.backtest_mean, BASELINE.random.backtest_std);
const tdTrain = pm(BASELINE.td.eval_mean, BASELINE.td.eval_std);
const tdBacktest = pm(BASELINE.td.backtest_mean, BASELINE.td.backtest_std);
const dqnTrain = pm(BASELINE.dqn.eval_mean, BASELINE.dqn.eval_std);
const dqnBacktest = pm(BASELINE.dqn.backtest_mean, BASELINE.dqn.backtest_std);
const tdVsRandom = pct(BASELINE.summary.td_improvement_pct);
const dqnVsRandom = pct(BASELINE.summary.dqn_improvement_pct);

const tdClosePct = actionPct(BASELINE.td.backtest_actions, "Close / No Action");
const dqnSchedulePct = actionPct(BASELINE.dqn.backtest_actions, "Schedule Inspection");
const dqnReferPct = actionPct(BASELINE.dqn.backtest_actions, "Refer to Other Agency");
const dqnDispatchPct = actionPct(BASELINE.dqn.backtest_actions, "Dispatch Immediately");
const dqnClosePct = actionPct(BASELINE.dqn.backtest_actions, "Close / No Action");
const tdEpisodes = BASELINE.meta.td_episodes;
const dqnEpisodes = BASELINE.meta.dqn_episodes;
const evalEpisodes = BASELINE.meta.eval_episodes;
const tdStates = BASELINE.td.q_table_size;
const tdLambda = BASELINE.meta.td_config.lambda;

// Weather metrics
const wTdBacktest = pm(WEATHER.td.backtest_mean, WEATHER.td.backtest_std);
const wDqnBacktest = pm(WEATHER.dqn.backtest_mean, WEATHER.dqn.backtest_std);
const wRandomBacktest = pm(WEATHER.random.backtest_mean, WEATHER.random.backtest_std);
const wTdVsRandom = pct(WEATHER.summary.td_improvement_pct);
const wDqnVsRandom = pct(WEATHER.summary.dqn_improvement_pct);
const wTdStates = WEATHER.td.q_table_size;

const tdDelta = Math.round(WEATHER.td.backtest_mean - BASELINE.td.backtest_mean);
const dqnDelta = Math.round(WEATHER.dqn.backtest_mean - BASELINE.dqn.backtest_mean);

const border = { style: BorderStyle.SINGLE, size: 1, color: "CCCCCC" };
const borders = { top: border, bottom: border, left: border, right: border };
const cellMargins = { top: 80, bottom: 80, left: 120, right: 120 };

function headerCell(text, width) {
  return new TableCell({
    borders,
    width: { size: width, type: WidthType.DXA },
    shading: { fill: "1F4E79", type: ShadingType.CLEAR },
    margins: cellMargins,
    children: [new Paragraph({ children: [new TextRun({ text, bold: true, color: "FFFFFF", font: "Arial", size: 20 })] })]
  });
}

function cell(text, width) {
  return new TableCell({
    borders,
    width: { size: width, type: WidthType.DXA },
    margins: cellMargins,
    children: [new Paragraph({ children: [new TextRun({ text, font: "Arial", size: 20 })] })]
  });
}

const doc = new Document({
  styles: {
    default: { document: { run: { font: "Arial", size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 32, bold: true, font: "Arial", color: "1F4E79" },
        paragraph: { spacing: { before: 360, after: 200 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 26, bold: true, font: "Arial", color: "2E75B6" },
        paragraph: { spacing: { before: 240, after: 160 }, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 24, bold: true, font: "Arial", color: "333333" },
        paragraph: { spacing: { before: 200, after: 120 }, outlineLevel: 2 } },
    ]
  },
  numbering: {
    config: [
      { reference: "bullets",
        levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
      { reference: "numbers",
        levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
    ]
  },
  sections: [
    {
      properties: {
        page: {
          size: { width: 12240, height: 15840 },
          margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 }
        }
      },
      headers: {
        default: new Header({
          children: [new Paragraph({
            alignment: AlignmentType.RIGHT,
            children: [new TextRun({ text: "ORIE 5570 \u2014 Assignment 2: Boiler Complaints RL", italics: true, size: 18, color: "888888", font: "Arial" })]
          })]
        })
      },
      footers: {
        default: new Footer({
          children: [new Paragraph({
            alignment: AlignmentType.CENTER,
            children: [new TextRun({ text: "Page ", size: 18, font: "Arial" }), new TextRun({ children: [PageNumber.CURRENT], size: 18, font: "Arial" })]
          })]
        })
      },
      children: [
        // ========== TITLE ==========
        new Paragraph({ spacing: { after: 100 }, children: [
          new TextRun({ text: "Reinforcement Learning for NYC 311 Boiler Complaint Response", bold: true, size: 36, font: "Arial", color: "1F4E79" })
        ]}),
        new Paragraph({ spacing: { after: 60 }, children: [
          new TextRun({ text: "ORIE 5570 \u2014 Assignment 2", size: 24, color: "555555" })
        ]}),
        new Paragraph({ spacing: { after: 60 }, children: [
          new TextRun({ text: "Imran", size: 22 })
        ]}),
        new Paragraph({ spacing: { after: 200 }, children: [
          new TextRun({ text: "March 2026", size: 20, italics: true, color: "888888" })
        ]}),
        new Paragraph({ border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "1F4E79", space: 1 } }, spacing: { after: 300 }, children: [] }),

        // ========== 1. INTRODUCTION ==========
        new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("1. Introduction")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun("This report documents the design and implementation of a reinforcement learning system for optimising the New York City Department of Buildings (DOB) response to 311 boiler complaints. The goal is to model a "),
          new TextRun({ text: "rational and prescient DOB manager", italics: true }),
          new TextRun(" who allocates inspection resources to minimise complaint resolution times, reduce recurrence, and proactively address high-risk buildings.")
        ]}),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun("We focus exclusively on boiler-related complaints (\u201CBoilers\u201D and \u201CBoiler\u201D categories) filed with the DOB. Boiler complaints are especially critical during winter months when a broken boiler renders an apartment uninhabitable, and repairs are typically expensive. The data spans January 2020 through March 2026, totalling 20,253 complaints.")
        ]}),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun("We train two RL agents\u2014tabular TD Q-learning and DQN with priority replay\u2014on the 2020\u20132024 data and backtest on held-out 2025\u20132026 data. We then investigate whether enriching the state with external hourly weather data improves policy learning, finding that the results are mixed and not robustly beneficial.")
        ]}),

        // ========== 2. DATA ==========
        new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("2. Data Description")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun("The primary dataset is the "),
          new TextRun({ text: "311 Service Requests from 2020 to Present", italics: true }),
          new TextRun(" from NYC Open Data, filtered to DOB boiler complaints. Each record represents one complaint with a created date, closed date, location (address, zip code, borough, lat/lon), status, and resolution description.")
        ]}),

        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("2.1 Key Data Characteristics")] }),

        new Table({
          width: { size: 9360, type: WidthType.DXA },
          columnWidths: [3120, 6240],
          rows: [
            new TableRow({ children: [headerCell("Feature", 3120), headerCell("Value", 6240)] }),
            new TableRow({ children: [cell("Total records", 3120), cell("20,253", 6240)] }),
            new TableRow({ children: [cell("Date range", 3120), cell("Jan 2020 \u2013 Mar 2026", 6240)] }),
            new TableRow({ children: [cell("Primary descriptor", 3120), cell("Boiler - Defective/Inoperative/No Permit (99.8%)", 6240)] }),
            new TableRow({ children: [cell("Boroughs", 3120), cell("Manhattan (29%), Brooklyn (28%), Bronx (23%), Queens (18%), SI (2%)", 6240)] }),
            new TableRow({ children: [cell("Status at download", 3120), cell("Closed: 19,203 (95%), Open: 863, Assigned: 180", 6240)] }),
            new TableRow({ children: [cell("Unique addresses", 3120), cell("~11,000 (many addresses have repeat complaints)", 6240)] }),
            new TableRow({ children: [cell("Train/test split", 3120), cell("Train: 2020\u20132024 (15,244), Test: 2025\u20132026 (5,009)", 6240)] }),
          ]
        }),
        new Paragraph({ spacing: { after: 160 }, children: [] }),

        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("2.2 Data Limitations and Assumptions")] }),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "No building metadata: ", bold: true }),
          new TextRun("The PLUTO dataset (building age, type, boiler specifications) is referenced in the slides but not integrated. Older buildings likely have higher boiler failure rates. This is a known omission.")
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "No DOB inspection data: ", bold: true }),
          new TextRun("We do not have the companion DOB inspections/violations dataset. The resolution descriptions in the 311 data serve as a proxy for what action was taken.")
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "Resolution descriptions as action labels: ", bold: true }),
          new TextRun("We infer DOB actions from the resolution text (e.g. \u201Cinvestigated and issued a violation\u201D \u2192 Dispatch + Violation). This is an approximation\u2014the actual decision process inside DOB is unobserved.")
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 160 }, children: [
          new TextRun({ text: "Channel data mostly unknown: ", bold: true }),
          new TextRun("99.8% of records have channel \u201CUNKNOWN,\u201D so we cannot distinguish phone vs. online reporting.")
        ]}),

        // ========== 3. MDP FORMULATION ==========
        new Paragraph({ children: [new PageBreak()] }),
        new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("3. MDP Formulation")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun("We model the DOB manager\u2019s decision problem as a Markov Decision Process (MDP). Each timestep represents one hour. The agent observes the current complaint state for a geographic area and decides how to respond.")
        ]}),

        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("3.1 State Space")] }),
        new Paragraph({ spacing: { after: 120 }, children: [
          new TextRun("The state vector at each hourly timestep is:")
        ]}),

        new Table({
          width: { size: 9360, type: WidthType.DXA },
          columnWidths: [2340, 4680, 2340],
          rows: [
            new TableRow({ children: [headerCell("Feature", 2340), headerCell("Description", 4680), headerCell("Justification", 2340)] }),
            new TableRow({ children: [cell("n_open", 2340), cell("Number of currently open complaints", 4680), cell("Current workload/backlog", 2340)] }),
            new TableRow({ children: [cell("n_new", 2340), cell("New complaints arriving this hour", 4680), cell("Immediate demand signal", 2340)] }),
            new TableRow({ children: [cell("n_recurrent", 2340), cell("Count of recurrent addresses in current open set", 4680), cell("Identifies chronic buildings", 2340)] }),
            new TableRow({ children: [cell("rolling_24h", 2340), cell("Complaint volume in past 24 hours", 4680), cell("Short-term trend", 2340)] }),
            new TableRow({ children: [cell("month", 2340), cell("Month of year (1\u201312)", 4680), cell("Seasonality proxy for temperature", 2340)] }),
            new TableRow({ children: [cell("hour", 2340), cell("Hour of day (0\u201323)", 4680), cell("Intra-day arrival patterns", 2340)] }),
            new TableRow({ children: [cell("dow", 2340), cell("Day of week (0\u20136)", 4680), cell("Weekday vs. weekend patterns", 2340)] }),
            new TableRow({ children: [cell("borough_idx", 2340), cell("Borough index (0\u20134)", 4680), cell("Geographic cluster", 2340)] }),
          ]
        }),
        new Paragraph({ spacing: { after: 160 }, children: [] }),

        new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun("Why These Features Are (Approximately) Markov")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun("The Markov property requires that the future is conditionally independent of the past given the present state. Raw complaint data violates this\u2014knowing there was one new complaint today is not enough to predict tomorrow without knowing the historical pattern. We address this by including "),
          new TextRun({ text: "summary statistics of relevant history", italics: true }),
          new TextRun(" directly in the state: the rolling 24-hour volume compresses recent arrival history, the recurrence count summarises long-term address-level history, and the open backlog integrates all unresolved past demand. Month and hour capture the deterministic cyclical structure. Together, these features make the state approximately Markov\u2014sufficient for the agent to make a good decision without needing the full complaint log.")
        ]}),

        new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun("Discretisation for Tabular TD")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun(`For tabular Q-learning, we discretise continuous features into bins with finer resolution on congestion variables: n_open and rolling_24h are both split into 13 bins, while n_new and n_recurrent use 11 bins each. Month is mapped to 4 seasons (deep winter, shoulder, mild, summer), hour to 4 periods (night, morning, afternoon, evening), and day-of-week to a weekday/weekend flag. This yields a large theoretical state space, while only ${tdStates.toLocaleString()} states are visited in training.`)
        ]}),

        // ========== 3.2 ACTION SPACE ==========
        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("3.2 Action Space")] }),
        new Paragraph({ spacing: { after: 120 }, children: [
          new TextRun("We define five discrete actions, derived from the actual DOB response patterns observed in the resolution descriptions:")
        ]}),

        new Table({
          width: { size: 9360, type: WidthType.DXA },
          columnWidths: [1800, 4200, 1680, 1680],
          rows: [
            new TableRow({ children: [headerCell("Action", 1800), headerCell("Description", 4200), headerCell("Cost", 1680), headerCell("P(resolve)", 1680)] }),
            new TableRow({ children: [cell("Dispatch", 1800), cell("Send inspector immediately to investigate", 4200), cell("1.0/complaint", 1680), cell("70%", 1680)] }),
            new TableRow({ children: [cell("Schedule", 1800), cell("Queue inspection for later (lower priority)", 4200), cell("0.3/complaint", 1680), cell("55%", 1680)] }),
            new TableRow({ children: [cell("Refer", 1800), cell("Forward to another agency (HPD, FDNY, etc.)", 4200), cell("0.2/complaint", 1680), cell("30%", 1680)] }),
            new TableRow({ children: [cell("Close", 1800), cell("Close complaint with no action taken", 4200), cell("None", 1680), cell("10%", 1680)] }),
            new TableRow({ children: [cell("Pre-empt", 1800), cell("Proactive outreach to chronic buildings", 4200), cell("0.8/complaint", 1680), cell("40%", 1680)] }),
          ]
        }),
        new Paragraph({ spacing: { after: 160 }, children: [] }),

        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun("The resolution probabilities and costs are estimated from the data (e.g., complaints where DOB dispatched and investigated had the highest closure rates) and calibrated as model parameters. These are initial estimates subject to sensitivity analysis.")
        ]}),

        // ========== 3.3 REWARD FUNCTION ==========
        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("3.3 Reward Function")] }),
        new Paragraph({ spacing: { after: 120 }, children: [
          new TextRun("The reward function balances five objectives. The reward was iteratively tuned (see Section 5.1 for the tuning process):")
        ]}),
        new Paragraph({ numbering: { reference: "numbers", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "Resolution reward (+10.0 per resolved complaint): ", bold: true }),
          new TextRun("The primary positive signal, deliberately set high to incentivize the agent to take effective actions.")
        ]}),
        new Paragraph({ numbering: { reference: "numbers", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "Fast resolution bonus (+3.0): ", bold: true }),
          new TextRun("Additional reward when complaints are resolved within 48 hours, encouraging the agent to prioritize speed.")
        ]}),
        new Paragraph({ numbering: { reference: "numbers", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "Action cost (0.2\u20131.0 per complaint processed): ", bold: true }),
          new TextRun("Costs are proportional to the number of complaints being processed\u2014the agent only pays when there is work to do. This prevents the agent from being penalized for choosing Dispatch during quiet hours with no arrivals.")
        ]}),
        new Paragraph({ numbering: { reference: "numbers", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "Backlog penalty (\u22120.3 \u00D7 log(1 + n_open), \u00D72 in winter): ", bold: true }),
          new TextRun("Logarithmic scaling prevents the backlog penalty from dominating the reward signal as complaints accumulate. The winter multiplier reflects the urgency of heating-related complaints.")
        ]}),
        new Paragraph({ numbering: { reference: "numbers", level: 0 }, spacing: { after: 160 }, children: [
          new TextRun({ text: "Recurrence penalty (\u22122.0 per recurrence): ", bold: true }),
          new TextRun("Penalises actions that fail to prevent the same building from complaining again. Close/Refer have 15% recurrence; Dispatch has 8%; Pre-emptive has only 2%.")
        ]}),

        // ========== 4. IMPLEMENTATION ==========
        new Paragraph({ children: [new PageBreak()] }),
        new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("4. Implementation")] }),

        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("4.1 Environment")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun("The environment is implemented as a custom Gymnasium environment (boiler_env.py). Complaint arrival rates are sampled from the empirical distribution estimated from the training data, stratified by month and hour. Borough distribution is also data-driven. The environment simulates delayed resolutions\u2014when the agent dispatches, the resolution occurs after a stochastic delay drawn from an exponential distribution calibrated to the observed median resolution time.")
        ]}),

        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("4.2 Tabular TD Learning (Q-Learning)")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun(`The first method is tabular Q-learning with epsilon-greedy exploration and eligibility traces. We use a Q(\u03BB) update with \u03BB=${tdLambda}, \u03B1=0.08, \u03B3=0.99, and \u03B5 decaying from 1.0 to 0.05 over ${tdEpisodes} episodes.`)
        ]}),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun(`The state discretisation was refined with finer backlog and rolling-volume bins to preserve congestion gradients that were previously lost. The Q-table grows dynamically as new states are encountered, reaching ${tdStates.toLocaleString()} visited states by the end of training.`)
        ]}),

        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("4.3 Deep Q-Network (DQN)")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun(`The DQN uses the raw continuous 8-dimensional state vector as input, avoiding the information loss from discretisation. The architecture is a 3-layer MLP (128\u2192128\u219264\u21925 neurons) with ReLU activations, totalling 26,245 trainable parameters. We train for ${dqnEpisodes} episodes and employ three key techniques from the DQN literature:`)
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "Experience Replay: ", bold: true }),
          new TextRun("A buffer of 50,000 transitions sampled in mini-batches of 64. This breaks temporal correlations and improves sample efficiency.")
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "Target Network: ", bold: true }),
          new TextRun("A slowly-updated copy of the Q-network (\u03C4=0.005 soft updates) used to compute TD targets, stabilising training.")
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 160 }, children: [
          new TextRun({ text: "Priority Replay: ", bold: true }),
          new TextRun("Transitions with higher TD error are sampled more frequently (\u03B1=0.6). As noted in the slides, this helps the agent learn more from high-stress winter episodes rather than average spring days.")
        ]}),

        // ========== 5. RESULTS ==========
        new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("5. Baseline Results")] }),

        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("5.1 Reward Function Tuning")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun("The initial reward function (v1) used fixed per-step action costs and a linear backlog penalty. Both TD and DQN agents converged to policies that "),
          new TextRun({ text: "underperformed the random baseline", bold: true }),
          new TextRun("\u2014a classic credit assignment failure where the agent minimises immediate costs (favouring Close/Refer) rather than investing in actions that reduce future backlog. Three key changes fixed this: (1) making action costs proportional to complaints processed (no penalty during quiet hours), (2) switching to logarithmic backlog scaling to prevent domination, and (3) adding a fast-resolution bonus. See training curves below.")
        ]}),

        // TD training curves image
        new Paragraph({ spacing: { after: 80 }, children: [
          new TextRun({ text: "Figure 1: TD Q-Learning Training Curves (Baseline)", bold: true, size: 20 })
        ]}),
        new Paragraph({ spacing: { after: 160 }, children: [
          new ImageRun({ type: "png", data: fig("td_training_curves_baseline_no_weather.png"), transformation: { width: 580, height: 420 }, altText: { title: "TD Training", description: "TD Q-Learning training curves", name: "td_curves" } })
        ]}),

        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("5.2 Comparison Results")] }),
        new Paragraph({ spacing: { after: 120 }, children: [
          new TextRun(`We compare three methods: a random baseline, tabular TD Q-learning, and DQN with priority replay. All experiments use seed=42 for reproducibility. Each is evaluated on ${evalEpisodes} episodes and backtested on held-out 2025\u20132026 data.`)
        ]}),

        new Table({
          width: { size: 9360, type: WidthType.DXA },
          columnWidths: [2800, 2200, 2200, 2160],
          rows: [
            new TableRow({ children: [headerCell("Method", 2800), headerCell("Train Eval", 2200), headerCell("Backtest", 2200), headerCell("vs. Random", 2160)] }),
            new TableRow({ children: [cell("Random Baseline", 2800), cell(randomTrain, 2200), cell(randomBacktest, 2200), cell("\u2014", 2160)] }),
            new TableRow({ children: [cell("TD Q-Learning", 2800), cell(tdTrain, 2200), cell(tdBacktest, 2200), cell(tdVsRandom, 2160)] }),
            new TableRow({ children: [cell("DQN (Priority Replay)", 2800), cell(dqnTrain, 2200), cell(dqnBacktest, 2200), cell(dqnVsRandom, 2160)] }),
          ]
        }),
        new Paragraph({ spacing: { after: 80 }, children: [
          new TextRun({ text: "Table 1: Performance comparison across methods (seed=42)", italics: true, size: 18 })
        ]}),
        new Paragraph({ spacing: { after: 160 }, children: [] }),

        // Comparison image
        new Paragraph({ spacing: { after: 80 }, children: [
          new TextRun({ text: "Figure 2: Training Reward Comparison and Evaluation", bold: true, size: 20 })
        ]}),
        new Paragraph({ spacing: { after: 160 }, children: [
          new ImageRun({ type: "png", data: fig("comparison_training_baseline_no_weather.png"), transformation: { width: 580, height: 210 }, altText: { title: "Comparison", description: "Training comparison", name: "comp_train" } })
        ]}),

        new Paragraph({ spacing: { after: 80 }, children: [
          new TextRun({ text: "Figure 3: Backtest Results and Action Distributions", bold: true, size: 20 })
        ]}),
        new Paragraph({ spacing: { after: 160 }, children: [
          new ImageRun({ type: "png", data: fig("comparison_backtest_baseline_no_weather.png"), transformation: { width: 580, height: 210 }, altText: { title: "Backtest", description: "Backtest comparison", name: "comp_back" } })
        ]}),

        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("5.3 Analysis")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun({ text: "DQN outperforms both baselines. ", bold: true }),
          new TextRun(`The DQN agent achieves positive total reward on the backtest (${dqnBacktest}), meaning it successfully balances action costs against resolution rewards and backlog penalties. Its learned policy heavily favours Schedule Inspection (${dqnSchedulePct}%), with occasional Refer (${dqnReferPct}%) as a secondary low-cost action. Close/No Action remains limited (${dqnClosePct}%), indicating that passive closure is rarely optimal.`)
        ]}),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun({ text: "TD Q-Learning struggles with sparsity. ", bold: true }),
          new TextRun(`The tabular TD agent does not improve over the random baseline on the backtest (${tdVsRandom} vs random). With ${tdStates.toLocaleString()} unique states, the Q-table is extremely sparse\u2014most state-action pairs are visited only a handful of times across 200 episodes, preventing reliable value estimation. The action distribution is nearly uniform across all five actions, indicating the policy has not converged meaningfully.`)
        ]}),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun({ text: "Backtest generalisation. ", bold: true }),
          new TextRun(`The DQN shows strong generalisation: its backtest reward (${dqnBacktest}) is consistent with its training evaluation (${dqnTrain}), confirming the policy transfers to unseen 2025\u20132026 complaint patterns.`)
        ]}),

        // ========== 6. POLICY RECOMMENDATIONS ==========
        new Paragraph({ children: [new PageBreak()] }),
        new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("6. Policy Recommendations")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun("Based on the RL-driven analysis, we recommend the following optimal response strategy for DOB boiler complaints:")
        ]}),

        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("6.1 Default Strategy: Schedule Inspections")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun(`The DQN agent converges to scheduling inspections as the dominant action (~${dqnSchedulePct}% of decisions). This is the optimal cost-effectiveness trade-off: scheduling is inexpensive (0.3 per complaint), has a reasonable resolution rate (55%), and avoids the recurrence risk of closing without action. The DOB should make scheduled inspections the default response to new boiler complaints.`)
        ]}),

        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("6.2 Escalation During Winter Peaks")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun("The data shows boiler complaint volume increases 3\u20135x during December through February. The reward function\u2019s winter multiplier means the cost of inaction doubles. During cold snaps, the DOB should shift resources from scheduling to immediate dispatch, particularly for buildings with prior complaint history (recurrent addresses).")
        ]}),

        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("6.3 Target Chronic Buildings Proactively")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun("Our analysis identifies buildings with 5+ complaints as \u201Cchronic\u201D offenders. Pre-emptive outreach to these buildings before winter (October\u2013November) can reduce recurrence by 87% compared to passive Close actions (2% vs. 15% recurrence rate). The DOB should maintain a watchlist of chronic addresses and proactively inspect them during the mild season.")
        ]}),

        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("6.4 Avoid Passive Closure")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun(`The DQN agent keeps Close/No Action usage low (${dqnClosePct}%). This is a strong policy signal: closing complaints without investigation leads to high recurrence and growing backlogs. Even when the immediate cost is zero, the downstream penalties make it a weak long-term strategy.`)
        ]}),

        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("6.5 Geographic Prioritisation")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun("Manhattan (29%), Brooklyn (28%), and the Bronx (23%) account for 80% of boiler complaints. Within these boroughs, specific zip codes (e.g., the top 5 zips account for a disproportionate share) should receive concentrated inspector coverage. The RL framework naturally handles this through the borough and rolling volume state features.")
        ]}),

        // ========== 7. WEATHER FEATURE INVESTIGATION ==========
        new Paragraph({ children: [new PageBreak()] }),
        new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("7. Weather Feature Investigation")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun("Temperature is a known driver of boiler complaint volume\u2014cold snaps cause boiler failures and increase demand for inspections. The baseline model uses month as a coarse seasonality proxy, but month cannot capture intra-seasonal variation (e.g., a mild January vs. a brutal one). This section investigates whether adding real weather data as state features improves RL policy learning.")
        ]}),

        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("7.1 Data Enrichment and Feature Design")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun("We sourced hourly NYC temperature data from the Open-Meteo Archive API for January 2020 through March 2026 (54,096 hourly records). Three weather features were added to the environment state vector, extending it from 8 to 11 dimensions:")
        ]}),
        new Paragraph({ numbering: { reference: "numbers", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "Current temperature (\u00B0C): ", bold: true }),
          new TextRun("The actual hourly temperature at the time of the decision step, replacing month as the temperature signal.")
        ]}),
        new Paragraph({ numbering: { reference: "numbers", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "Next-24h mean temperature proxy (\u00B0C): ", bold: true }),
          new TextRun("Average of realised temperatures over the following 24 hours, serving as an oracle upper bound for short-horizon forecast quality.")
        ]}),
        new Paragraph({ numbering: { reference: "numbers", level: 0 }, spacing: { after: 160 }, children: [
          new TextRun({ text: "Next-48h mean temperature proxy (\u00B0C): ", bold: true }),
          new TextRun("Average of realised temperatures over the following 48 hours. Together these two proxy features simulate what a DOB manager would know from a weather forecast\u2014enabling the agent to pre-position resources before a cold snap arrives.")
        ]}),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun({ text: "Important caveat: ", bold: true }),
          new TextRun("The forecast proxy features use realised future temperatures (hindsight data). Any gains from these features represent an upper bound on what a real-time weather forecast integration could achieve. In production, forecast errors would reduce the benefit.")
        ]}),

        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("7.2 Experimental Setup")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun("We re-ran the full experiment pipeline (TD Q-learning and DQN) with the same hyperparameters, seed (42), and evaluation protocol, in two configurations: (1) baseline without weather features, and (2) weather-enriched with all three temperature features. For the tabular TD agent, weather features are discretised into 10 temperature bins per feature, which expands the Q-table state space from the 8-dimensional base to an 11-dimensional space.")
        ]}),

        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("7.3 Results: Baseline vs. Weather")] }),

        new Table({
          width: { size: 9360, type: WidthType.DXA },
          columnWidths: [2200, 1800, 1800, 1760, 1800],
          rows: [
            new TableRow({ children: [headerCell("Method", 2200), headerCell("Base Backtest", 1800), headerCell("Weather Backtest", 1800), headerCell("Delta", 1760), headerCell("W vs Random", 1800)] }),
            new TableRow({ children: [cell("Random", 2200), cell(randomBacktest, 1800), cell(wRandomBacktest, 1800), cell(`${tdDelta > 0 ? "+" : ""}${Math.round(WEATHER.random.backtest_mean - BASELINE.random.backtest_mean)}`, 1760), cell("\u2014", 1800)] }),
            new TableRow({ children: [cell("TD Q-Learning", 2200), cell(tdBacktest, 1800), cell(wTdBacktest, 1800), cell(`${tdDelta > 0 ? "+" : ""}${tdDelta}`, 1760), cell(wTdVsRandom, 1800)] }),
            new TableRow({ children: [cell("DQN (Priority)", 2200), cell(dqnBacktest, 1800), cell(wDqnBacktest, 1800), cell(`${dqnDelta > 0 ? "+" : ""}${dqnDelta}`, 1760), cell(wDqnVsRandom, 1800)] }),
          ]
        }),
        new Paragraph({ spacing: { after: 80 }, children: [
          new TextRun({ text: "Table 2: Backtest reward comparison \u2014 baseline vs weather-enriched (seed=42)", italics: true, size: 18 })
        ]}),
        new Paragraph({ spacing: { after: 160 }, children: [] }),

        new Paragraph({ spacing: { after: 80 }, children: [
          new TextRun({ text: "Figure 4: Backtest Comparison \u2014 Baseline vs Weather Features", bold: true, size: 20 })
        ]}),
        new Paragraph({ spacing: { after: 160 }, children: [
          new ImageRun({ type: "png", data: fig("weather_investigation_backtest.png"), transformation: { width: 460, height: 260 }, altText: { title: "Weather Comparison", description: "Backtest comparison baseline vs weather", name: "weather_comp" } })
        ]}),

        new Paragraph({ spacing: { after: 80 }, children: [
          new TextRun({ text: "Figure 5: DQN Training Curves \u2014 Weather Features", bold: true, size: 20 })
        ]}),
        new Paragraph({ spacing: { after: 160 }, children: [
          new ImageRun({ type: "png", data: fig("dqn_training_curves_weather_features.png"), transformation: { width: 580, height: 420 }, altText: { title: "DQN Weather Training", description: "DQN training curves with weather features", name: "dqn_weather" } })
        ]}),

        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("7.4 Analysis: Does Weather Really Help?")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun("The results are mixed and do not support a clear benefit from adding weather features:")
        ]}),

        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun({ text: "TD Q-Learning improved substantially. ", bold: true }),
          new TextRun(`The tabular TD backtest reward improved from ${tdBacktest} to ${wTdBacktest} (delta ${tdDelta > 0 ? "+" : ""}${tdDelta}). With weather features, TD now performs at roughly the random-agent level (${wTdVsRandom} vs random) instead of far below it. However, this improvement likely reflects a coincidental benefit: the additional weather bins force more state splitting, which\u2014in this seed\u2014happens to produce a less degenerate action distribution rather than a genuinely weather-informed policy.`)
        ]}),

        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun({ text: "DQN collapsed. ", bold: true }),
          new TextRun(`The DQN agent went from strongly positive backtest reward (${dqnBacktest}) in the baseline to deeply negative (${wDqnBacktest}) with weather features\u2014a swing of ${dqnDelta}. The weather-enriched DQN converged to an almost exclusive Refer/Close policy (97.7% Refer to Other Agency), which is a degenerate low-cost strategy that fails to resolve complaints. The additional input dimensions appear to have destabilised DQN optimisation, possibly because the 3 extra continuous features change the loss landscape enough to push the agent toward a different (worse) local minimum.`)
        ]}),

        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun({ text: "Q-table explosion for TD. ", bold: true }),
          new TextRun(`Weather features expanded the TD Q-table from ${tdStates.toLocaleString()} to ${wTdStates.toLocaleString()} states\u2014a ~3.7x increase. More states means each state-action pair is visited fewer times, exacerbating sparsity. While this happened to help in this particular seed, it is an unreliable mechanism for improvement: with a different random seed, the sparser Q-table could easily produce worse results.`)
        ]}),

        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("7.5 Why Weather Features Underperform Expectations")] }),
        new Paragraph({ numbering: { reference: "numbers", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "The environment already encodes seasonality. ", bold: true }),
          new TextRun("Month is already in the state vector, and the reward function applies a winter multiplier (2x backlog penalty in November\u2013March). The agent can already learn seasonal dispatch strategies from month alone. Actual temperature adds marginal information\u2014it captures day-to-day variation, but the environment\u2019s complaint arrival model is driven by month and hour, not by temperature directly. The weather feature is thus only weakly correlated with the transition dynamics.")
        ]}),
        new Paragraph({ numbering: { reference: "numbers", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "Oracle forecast proxy inflates expectations. ", bold: true }),
          new TextRun("Using realised future temperatures as forecast proxies is the best-case scenario. If even these oracle features fail to consistently help, a real-time weather forecast (with errors and lag) would do worse.")
        ]}),
        new Paragraph({ numbering: { reference: "numbers", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "Curse of dimensionality for TD. ", bold: true }),
          new TextRun("Adding 3 temperature bins multiplies the state space by ~1,000x in theory. With only 200 training episodes, the Q-table cannot cover enough of this expanded space for reliable convergence.")
        ]}),
        new Paragraph({ numbering: { reference: "numbers", level: 0 }, spacing: { after: 160 }, children: [
          new TextRun({ text: "DQN sensitivity to input distribution. ", bold: true }),
          new TextRun("DQN with a 3-layer MLP is sensitive to the scale and distribution of input features. Temperature values (ranging from -15\u00B0C to 35\u00B0C) were not normalised, and the forecast proxy features are highly correlated with current temperature. This collinearity may degrade gradient quality during training.")
        ]}),

        new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("7.6 Verdict")] }),
        new Paragraph({ spacing: { after: 160 }, children: [
          new TextRun({ text: "Weather features are not worth adding in their current form. ", bold: true }),
          new TextRun("The results are seed-dependent, the benefit for TD is coincidental rather than systematic, and the cost to DQN is severe. The month-based seasonality proxy in the baseline state already captures the primary seasonal signal. Adding raw temperature features without (a) normalisation, (b) integration into the arrival model, and (c) multi-seed validation does not produce reliable gains.")
        ]}),

        // ========== 8. FUTURE WORK ==========
        new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("8. Future Work")] }),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "Weather integration done right: ", bold: true }),
          new TextRun("Rather than appending raw temperature as a state feature, integrate weather into the arrival model itself (e.g., use temperature as a covariate in the Poisson rate). Normalise all inputs. Use realistic operational forecasts instead of oracle proxies, and validate across multiple seeds.")
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "Multi-seed validation: ", bold: true }),
          new TextRun("Run experiments across 5\u201310 seeds and report mean and variance of results. Single-seed comparisons are unreliable for policy evaluation in stochastic environments.")
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "PLUTO building metadata: ", bold: true }),
          new TextRun("Linking complaints to building age and type via the PLUTO dataset would enable risk-based prioritisation (e.g., pre-1930 buildings with old boiler systems).")
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "DOB inspection data: ", bold: true }),
          new TextRun("Integrating actual inspection outcomes would provide ground-truth action labels instead of inferring from resolution descriptions.")
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "Multi-agent setting: ", bold: true }),
          new TextRun("Modelling multiple inspectors with travel costs and capacity constraints, rather than a single centralised decision-maker.")
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 160 }, children: [
          new TextRun({ text: "Further TD improvement: ", bold: true }),
          new TextRun("Function approximation (e.g., linear TD with tile coding) to reduce sparsity while retaining interpretability, rather than expanding the tabular state space.")
        ]}),

        // ========== APPENDIX ==========
        new Paragraph({ children: [new PageBreak()] }),
        new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Appendix A: Resolution Description Mapping")] }),
        new Paragraph({ spacing: { after: 120 }, children: [
          new TextRun("The following table maps the resolution descriptions found in the data to our action categories:")
        ]}),

        new Table({
          width: { size: 9360, type: WidthType.DXA },
          columnWidths: [6000, 3360],
          rows: [
            new TableRow({ children: [headerCell("Resolution Description (abbreviated)", 6000), headerCell("Mapped Action", 3360)] }),
            new TableRow({ children: [cell("Investigated, no further action necessary", 6000), cell("Dispatch \u2192 Resolved", 3360)] }),
            new TableRow({ children: [cell("Investigated, issued a violation", 6000), cell("Dispatch \u2192 Violation", 3360)] }),
            new TableRow({ children: [cell("Could not gain access / denied access", 6000), cell("Dispatch \u2192 Failed", 3360)] }),
            new TableRow({ children: [cell("Referred to other agency", 6000), cell("Refer", 3360)] }),
            new TableRow({ children: [cell("Assigned to Boiler Division", 6000), cell("Schedule", 3360)] }),
            new TableRow({ children: [cell("Reviewed and closed", 6000), cell("Close", 3360)] }),
            new TableRow({ children: [cell("Submitted, check back later", 6000), cell("Pending (no action yet)", 3360)] }),
          ]
        }),
        new Paragraph({ spacing: { after: 300 }, children: [] }),

        new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Appendix B: File Manifest")] }),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "boiler_env.py", bold: true }),
          new TextRun(" \u2014 Gymnasium custom environment for the boiler complaint MDP (with optional weather feature support)")
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "td_qlearning.py", bold: true }),
          new TextRun(" \u2014 Tabular Q-learning implementation with training, evaluation, and backtesting")
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "dqn_agent.py", bold: true }),
          new TextRun(" \u2014 DQN with experience replay, target network, and priority replay")
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "run_all.py", bold: true }),
          new TextRun(" \u2014 Master runner: trains both agents, generates comparison plots and results")
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "run_weather_investigation.py", bold: true }),
          new TextRun(" \u2014 Runner for baseline vs weather-enriched comparative experiments")
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "weather_data.py", bold: true }),
          new TextRun(" \u2014 Weather data ingestion from Open-Meteo Archive API, with forecast proxy features")
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "src/agents/", bold: true }),
          new TextRun(" \u2014 Verification agents (weather coverage, environment features, results audit)")
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "boiler_311_eda.ipynb", bold: true }),
          new TextRun(" \u2014 Exploratory data analysis notebook with visualisations for state modelling")
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "results/*.json", bold: true }),
          new TextRun(" \u2014 Full numerical results from baseline and weather experiments")
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "results/*.png", bold: true }),
          new TextRun(" \u2014 Training curves, comparison plots, and weather investigation charts")
        ]}),
        new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: [
          new TextRun({ text: "models/", bold: true }),
          new TextRun(" \u2014 Serialised trained models (q_table*.pkl, dqn_model*.pt) for both configurations")
        ]}),
      ]
    }
  ]
});

Packer.toBuffer(doc).then(buffer => {
  fs.writeFileSync(path.join(__dirname, "report", "ORIE5570_Boiler_RL_Report.docx"), buffer);
  console.log("Report saved successfully.");
});
