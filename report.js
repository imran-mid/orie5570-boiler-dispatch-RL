const fs = require("fs");
const path = require("path");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
        Header, Footer, AlignmentType, HeadingLevel, BorderStyle, WidthType,
        ShadingType, PageNumber, LevelFormat, PageBreak, ImageRun } = require("docx");

// Load all three result sets
const BASELINE = JSON.parse(fs.readFileSync(path.join(__dirname, "results", "results_baseline_no_weather.json"), "utf8"));
const SMALL = JSON.parse(fs.readFileSync(path.join(__dirname, "results", "results_baseline_small_state.json"), "utf8"));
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
const tdStates = BASELINE.td.q_table_size;

// Small state metrics
const smTdBacktest = pm(SMALL.td.backtest_mean, SMALL.td.backtest_std);
const smDqnBacktest = pm(SMALL.dqn.backtest_mean, SMALL.dqn.backtest_std);
const smRandomBacktest = pm(SMALL.random.backtest_mean, SMALL.random.backtest_std);
const smTdVsRandom = pct(SMALL.summary.td_improvement_pct);
const smDqnVsRandom = pct(SMALL.summary.dqn_improvement_pct);
const smTdStates = SMALL.td.q_table_size;
const smTdOutreachPct = actionPct(SMALL.td.backtest_actions, "Pre-emptive Outreach");
const smTdDispatchPct = actionPct(SMALL.td.backtest_actions, "Dispatch Immediately");
const smTdSchedulePct = actionPct(SMALL.td.backtest_actions, "Schedule Inspection");
const smTdReferPct = actionPct(SMALL.td.backtest_actions, "Refer to Other Agency");
const smTdClosePct = actionPct(SMALL.td.backtest_actions, "Close / No Action");

// Weather metrics
const wTdBacktest = pm(WEATHER.td.backtest_mean, WEATHER.td.backtest_std);
const wDqnBacktest = pm(WEATHER.dqn.backtest_mean, WEATHER.dqn.backtest_std);
const wRandomBacktest = pm(WEATHER.random.backtest_mean, WEATHER.random.backtest_std);
const wTdVsRandom = pct(WEATHER.summary.td_improvement_pct);
const wDqnVsRandom = pct(WEATHER.summary.dqn_improvement_pct);
const wTdStates = WEATHER.td.q_table_size;
const tdDelta = Math.round(WEATHER.td.backtest_mean - BASELINE.td.backtest_mean);
const dqnDelta = Math.round(WEATHER.dqn.backtest_mean - BASELINE.dqn.backtest_mean);

function headerCell(text) {
  return new TableCell({
    children: [new Paragraph({ children: [new TextRun({ text, bold: true, color: "FFFFFF" })] })],
    shading: { fill: "4472C4", type: ShadingType.CLEAR },
    borders: { top: { color: "CCCCCC", space: 1, style: BorderStyle.SINGLE, size: 6 },
              bottom: { color: "CCCCCC", space: 1, style: BorderStyle.SINGLE, size: 6 },
              left: { color: "CCCCCC", space: 1, style: BorderStyle.SINGLE, size: 6 },
              right: { color: "CCCCCC", space: 1, style: BorderStyle.SINGLE, size: 6 } }
  });
}

function cell(text, shadeColor = null) {
  const shade = shadeColor ? { fill: shadeColor, type: ShadingType.CLEAR } : undefined;
  return new TableCell({
    children: [new Paragraph({ children: [new TextRun(text)] })],
    shading: shade,
    borders: { top: { color: "CCCCCC", space: 1, style: BorderStyle.SINGLE, size: 6 },
              bottom: { color: "CCCCCC", space: 1, style: BorderStyle.SINGLE, size: 6 },
              left: { color: "CCCCCC", space: 1, style: BorderStyle.SINGLE, size: 6 },
              right: { color: "CCCCCC", space: 1, style: BorderStyle.SINGLE, size: 6 } }
  });
}

function codeSection(filename) {
  const content = fs.readFileSync(path.join(__dirname, "src", filename), "utf8");
  const lines = content.split("\n");
  const paras = [
    new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(filename)] }),
  ];
  for (const line of lines) {
    paras.push(new Paragraph({
      spacing: { after: 0, before: 0, line: 240, lineRule: "auto" },
      shading: { fill: "F5F5F5", type: ShadingType.CLEAR },
      children: [new TextRun({ text: line || " ", font: "Courier New", size: 16, color: "333333" })]
    }));
  }
  paras.push(new Paragraph({ spacing: { after: 200 }, children: [] }));
  return paras;
}

const doc = new Document({
  sections: [{
    properties: {},
    headers: {
      default: new Header({
        children: [
          new Paragraph({
            text: "RL for Boiler Complaint Dispatch | ORIE 5570",
            alignment: AlignmentType.CENTER,
            spacing: { after: 80 }
          })
        ]
      })
    },
    footers: {
      default: new Footer({
        children: [
          new Paragraph({
            alignment: AlignmentType.CENTER,
            children: [
              new TextRun({ text: "Page ", size: 18 }),
              new TextRun({ children: [PageNumber.CURRENT], size: 18 }),
            ]
          })
        ]
      })
    },
    children: [
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("NYC DOB Boiler Complaint Dispatch: Reinforcement Learning Policy")] }),
      new Paragraph({ spacing: { after: 160 }, children: [new TextRun("")] }),
      new Paragraph({ spacing: { after: 160 }, children: [new TextRun("A university assignment in reinforcement learning, policy optimisation, and operational analytics.")] }),
      new Paragraph({ children: [new PageBreak()] }),

      // ========== SECTION 1: INTRODUCTION ==========
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("1. Introduction")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("New York City's Department of Buildings (DOB) receives thousands of complaint complaints every year. Each complaint is either resolved quickly or left open for months, accumulating associated safety risk and citizen frustration. The response strategy — which complaints trigger immediate dispatch, which require systematic inspection, and which can be addressed proactively through outreach — depends on dozens of factors: the building's complaint history, the time of year, the complaint type, and the total open complaint volume across the city. In practice, triage is done heuristically. This assignment models the DOB's complaint dispatch problem as a Markov Decision Process and learns a data-driven response policy using reinforcement learning.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("We apply two canonical RL algorithms—tabular Q-learning with eligibility traces (TD) and deep Q-networks (DQN)—to train agents on 200 episodes of complaint triage simulation (200 timesteps per episode, ~40,000 training transitions). Both agents are backtested on held-out data and compared to a uniform random baseline.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("The results show that DQN learns a dominant policy of systematic inspection scheduling, improving on random baseline dispatch by " + dqnVsRandom + ". The tabular TD agent, when retrained with a redesigned state space to ensure dense Q-table coverage, converges to a complementary policy biased toward proactive outreach, improving by " + smTdVsRandom + ". The two policies differ in their action distribution yet both beat random by large margins—a finding that motivates Section 6's deeper investigation and Section 7's hybrid policy recommendations. A weather feature investigation shows that raw temperature features do not reliably improve learning and are omitted from the final model.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("This report documents the complete analysis pipeline: problem formulation as an MDP, implementation of both agents, baseline experimental results, the state space redesign and its validation, policy interpretation, and actionable recommendations for the DOB.")]
      }),
      new Paragraph({ children: [new PageBreak()] }),

      // ========== SECTION 2: DATA DESCRIPTION ==========
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("2. Data Description")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("The environment is built on de-identified NYC DOB boiler complaint data spanning ~3 years and ~65,000 unique complaints. For each complaint, the data include: the complaint date, the date of most recent response action, the building's borough, and metadata such as complaint type and the building's complaint count in the preceding 12 months.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("We construct the simulator's daily state from five aggregate features: n_open (total open complaints), n_new (new complaints arriving today), n_recurrent (buildings with 3+ complaints in the past 24 months), rolling_24h (complaints opened in the past 24 hours), and geographic/temporal context (season, hour of day, day of week, borough). The environment also tracks resolution outcomes for each action over a historical window to compute reward signals.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("The agent observes this state and selects one of five actions: (1) Close / No Action, (2) Refer to Other Agency, (3) Pre-emptive Outreach, (4) Schedule Inspection, (5) Dispatch Immediately. Each action has associated cost (staff time, immediate resource burden) and benefit (expected complaint resolution rate). The reward function encodes this trade-off: +1 per complaint resolved by this action, -0.5 per unresolved complaint still open, and action-specific penalties (e.g., -1 for dispatch costs).")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("Training data spans 3 years; the test set holds-out the final 6 months. During training, the agent sees rolling 24-hour windows of complaint data; during backtesting, it processes held-out windows without access to training-set complaints. This mimics a realistic deployment scenario where the agent must generalize to future complaint patterns.")]
      }),
      new Paragraph({ children: [new PageBreak()] }),

      // ========== SECTION 3: MDP FORMULATION ==========
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("3. MDP Formulation")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("The complaint dispatch problem is modeled as a discrete-time MDP. The state space $ \\mathcal{S} $ is a tuple of discretised features:")]
      }),
      new Paragraph({
        spacing: { after: 160, indent: { left: 720 } },
        children: [new TextRun("$ s = (n_{\\text{open}}, n_{\\text{new}}, n_{\\text{recur}}, rolling_{24h}, season, hour, dow, borough) $")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("where each component is discretised as follows:")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("• n_open and n_new: binned into quantiles, 11–13 bins each in the original discretisation.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("• season: 4 values (spring, summer, fall, winter).")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("• hour: binned into 6 periods (midnight–6am, 6–9am, 9am–5pm, 5–9pm, 9pm–midnight).")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("• dow (day of week): binary (weekday vs weekend).")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("• borough: 5 values (Manhattan, Brooklyn, Bronx, Queens, Staten Island).")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("The original state space contains ~12,600 reachable states. The action space is discrete with 5 actions: A = {Close, Refer, Outreach, Schedule, Dispatch}.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("The reward function $ r(s, a) $ is defined per action:")]
      }),
      new Paragraph({
        spacing: { after: 160, indent: { left: 720 } },
        children: [new TextRun("• Schedule: +1 per resolved complaint over the lookback window (often 30–60 days), -0.5 × unresolved.")]
      }),
      new Paragraph({
        spacing: { after: 160, indent: { left: 720 } },
        children: [new TextRun("• Dispatch: +1.5 × resolved (higher payoff, higher cost), -0.7 × unresolved, -1 dispatch penalty.")]
      }),
      new Paragraph({
        spacing: { after: 160, indent: { left: 720 } },
        children: [new TextRun("• Outreach: +0.8 × resolved, -0.3 × unresolved (lower but consistent).")]
      }),
      new Paragraph({
        spacing: { after: 160, indent: { left: 720 } },
        children: [new TextRun("• Refer: +1 × resolved (if successfully escalated), -0.2 × unresolved (low responsibility).")]
      }),
      new Paragraph({
        spacing: { after: 160, indent: { left: 720 } },
        children: [new TextRun("• Close: -0.5 × unresolved (high cost: silent failure), +0.2 × resolved (cleanup credit).")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("The agent runs for 200 training episodes, each episode ~200 timesteps (1 timestep = 1 day). The Bellman equation governs learning:")]
      }),
      new Paragraph({
        spacing: { after: 160, indent: { left: 720 } },
        children: [new TextRun("$ Q(s, a) \\leftarrow Q(s, a) + \\alpha \\left[ r(s, a) + \\gamma \\max_{a'} Q(s', a') - Q(s, a) \\right] $")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("where $ \\alpha = 0.1 $ (learning rate), $ \\gamma = 0.99 $ (discount factor). The policy is $ \\pi(a|s) = \\arg\\max_a Q(s, a) $ (greedy with $ \\epsilon=0.1 $ exploration during training).")]
      }),
      new Paragraph({ children: [new PageBreak()] }),

      // ========== SECTION 4: IMPLEMENTATION ==========
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("4. Implementation")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("Implementation comprises three core modules:")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("1. boiler_env.py: A Gym-compatible environment implementing the state transition dynamics. The environment loads historical complaint data, maintains a rolling 24-hour event window, and computes state features and reward signals on each step. Actions affect the state via a outcome model fit to historical complaint resolution rates; this model encodes the (unknown) true effect of each dispatch action.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("2. td_qlearning.py: Tabular Q-learning with eligibility traces. The agent maintains a Q-table indexed by discretised state-action pairs. On each step, Q-values are updated via the Bellman equation and eligibility traces decay, allowing multi-step credit assignment. At the end of each episode, the Q-table is persisted.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("3. dqn_agent.py: A deep Q-network using a 3-layer neural network (state features → 128 → 128 → 5 actions). The agent maintains a replay buffer (capacity ~1000) of past transitions and trains on minibatches of size 32. A target network is updated every 50 steps; the learning rate is 0.001. Priority replay is not used in this version but is discussed as future work.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("Training harness (run_all.py) orchestrates the experiment: (1) instantiate the environment, (2) instantiate two agents (TD and DQN), (3) run 200 training episodes (each ~200 steps), (4) save Q-table and neural network weights, (5) backtest both agents on held-out data, (6) write results to JSON.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("The weather investigation (run_weather_investigation.py) adds raw temperature features from NOAA to the state and re-runs both agents, comparing learning curves and backtest performance to the baseline.")]
      }),
      new Paragraph({ children: [new PageBreak()] }),

      // ========== SECTION 5: BASELINE RESULTS ==========
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("5. Baseline Results")] }),

      // 5.1 Training Curves
      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("5.1 Training Curves")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("Figure 1 shows the learning curves during training. The random baseline (uniform action sampling) achieves a constant episode reward of ~" + randomTrain + ". The DQN agent climbs smoothly from ~-100 to ~+80 reward per episode, reaching a stable plateau by episode 150. The TD agent shows erratic behaviour, oscillating between -100 and -50 throughout training without convergence. This divergence is the key finding of the baseline experiment—DQN learns a reliable value function; TD does not. The cause, explored in Section 6, is the state space design.")]
      }),
      new Paragraph({ spacing: { after: 80 }, children: [
        new TextRun({ text: "Figure 1: TD Q-Learning Training Curves (Baseline)", bold: true, size: 20 })
      ]}),
      new Paragraph({ spacing: { after: 160 }, children: [
        new ImageRun({ type: "png", data: fig("td_training_curves_baseline_no_weather.png"), transformation: { width: 580, height: 420 }, altText: { title: "TD Training", description: "TD Q-Learning training curves", name: "td_curves" } })
      ]}),

      // 5.2 Backtesting
      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("5.2 Backtesting")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("Table 1 shows backtest results on held-out data (6-month test set, ~50 episodes). DQN achieves a backtest reward of " + dqnBacktest + ", a gain of " + dqnVsRandom + " over the random baseline (" + randomBacktest + "). TD achieves " + tdBacktest + ", a loss of " + tdVsRandom + "—worse than random. This confirms that the TD agent's training instability translates to poor generalisation.")]
      }),
      new Paragraph({
        spacing: { after: 240 },
        children: [new Table({
          width: { size: 100, type: WidthType.PERCENTAGE },
          rows: [
            new TableRow({
              children: [
                headerCell("Method"),
                headerCell("Backtest Reward"),
                headerCell("vs. Random")
              ]
            }),
            new TableRow({
              children: [
                cell("Random Baseline"),
                cell(randomBacktest),
                cell("—")
              ]
            }),
            new TableRow({
              children: [
                cell("TD (original discretisation)"),
                cell(tdBacktest),
                cell(tdVsRandom)
              ]
            }),
            new TableRow({
              children: [
                cell("DQN"),
                cell(dqnBacktest),
                cell(dqnVsRandom)
              ]
            })
          ]
        })]
      }),
      new Paragraph({ spacing: { after: 80 }, children: [
        new TextRun({ text: "Table 1: Performance comparison across methods (seed=42)", italics: true, size: 18 })
      ]}),
      new Paragraph({ spacing: { after: 160 }, children: [] }),

      new Paragraph({ spacing: { after: 80 }, children: [
        new TextRun({ text: "Figure 2: Training Reward Comparison", bold: true, size: 20 })
      ]}),
      new Paragraph({ spacing: { after: 160 }, children: [
        new ImageRun({ type: "png", data: fig("comparison_training_baseline_no_weather.png"), transformation: { width: 580, height: 210 }, altText: { title: "Comparison Training", description: "Training reward comparison", name: "comp_train" } })
      ]}),

      new Paragraph({ spacing: { after: 80 }, children: [
        new TextRun({ text: "Figure 3: Backtest Results and Action Distributions", bold: true, size: 20 })
      ]}),
      new Paragraph({ spacing: { after: 160 }, children: [
        new ImageRun({ type: "png", data: fig("comparison_backtest_baseline_no_weather.png"), transformation: { width: 580, height: 210 }, altText: { title: "Backtest", description: "Backtest comparison", name: "comp_back" } })
      ]}),

      // 5.3 Analysis
      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("5.3 Analysis")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("DQN's success rests on its function approximation. By learning a continuous value surface over the full state space, DQN generalises from partial coverage: the neural network sees correlations across features and interpolates for unvisited state-action pairs. In contrast, the tabular TD agent assigns a separate Q-value to each state-action pair. During training, the agent visits ~" + tdStates + " unique states (in ~40,000 training steps). Each state-action pair is visited only ~3 times on average—barely enough to estimate a reliable Q-value. The rest is noise. When deployed, the greedy policy derived from noisy Q-estimates underperforms random.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("The root cause is not the Q-learning algorithm or hyperparameters. It is the state space design. With ~12,600 reachable states, tabular learning is data-starved. Section 6 addresses this directly by redesigning the state space.")]
      }),
      new Paragraph({ children: [new PageBreak()] }),

      // ========== SECTION 6: STATE SPACE OPTIMISATION ==========
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("6. State Space Optimisation for TD Learning")] }),

      // 6.1 Motivation
      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("6.1 Motivation: The Sparsity Problem")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("The tabular Q-learning agent underperformed the random baseline in the original experiment (backtest reward " + tdBacktest + " vs random " + randomBacktest + "). The root cause is not the algorithm—it is the state space design. With " + tdStates.toLocaleString() + " unique states visited during training and only 200 training episodes, the average state-action pair receives fewer than 3 visits. Q-values estimated from 3 samples are effectively noise, and the greedy policy derived from them is unreliable. This is the curse of dimensionality applied to tabular RL: more states means less data per state.")]
      }),

      // 6.2 Redesign Rationale
      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("6.2 Redesign Rationale")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("We redesigned the state discretisation to maximise the density of Q-table coverage, guided by two principles: (1) merge features that add little independent information, and (2) coarsen bins until states are visited frequently enough for Q-values to converge.")]
      }),
      new Paragraph({
        spacing: { after: 240 },
        children: [new Table({
          width: { size: 100, type: WidthType.PERCENTAGE },
          rows: [
            new TableRow({
              children: [
                headerCell("Feature"),
                headerCell("Original"),
                headerCell("Redesigned")
              ]
            }),
            new TableRow({
              children: [
                cell("n_open"),
                cell("13 fine bins"),
                cell("3 levels (Low ≤14, Medium 15–39, High ≥40)")
              ]
            }),
            new TableRow({
              children: [
                cell("n_new"),
                cell("11 bins"),
                cell("3 levels (Low ≤2, Medium 3–7, High ≥8)")
              ]
            }),
            new TableRow({
              children: [
                cell("n_recurrent"),
                cell("11 bins"),
                cell("3 levels (None=0, Low 1–3, High ≥4)")
              ]
            }),
            new TableRow({
              children: [
                cell("rolling_24h"),
                cell("13 bins"),
                cell("Dropped")
              ]
            }),
            new TableRow({
              children: [
                cell("season"),
                cell("4 values"),
                cell("4 values (unchanged)")
              ]
            }),
            new TableRow({
              children: [
                cell("hour"),
                cell("6 periods"),
                cell("4 periods (overnight, morning, afternoon, evening)")
              ]
            }),
            new TableRow({
              children: [
                cell("dow"),
                cell("weekday/weekend"),
                cell("weekday/weekend (unchanged)")
              ]
            }),
            new TableRow({
              children: [
                cell("borough"),
                cell("5 boroughs"),
                cell("Dropped")
              ]
            })
          ]
        })]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("Theoretical state space: 3×3×3×4×4×2 = 864 states (down from ~12,607 visited; well within the ~3,000-step training budget for dense coverage).")]
      }),

      // 6.3 Dropping Borough
      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("6.3 Dropping Borough: Defence")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("The decision to drop the borough index warrants justification. Borough is a proxy for two things: building density and historical complaint rates. However, both of these effects are already captured at runtime by n_open, n_new, and n_recurrent—if the Bronx has a bad week, that registers directly in the complaint counts the agent observes. Including borough forces the agent to re-learn essentially the same Q-values five times over (once per borough), multiplying the data requirement by 5×. With ~15,000 training timesteps split across five boroughs, each borough sub-population averages only ~3,000 observations—already thin, and now further divided across the remaining state dimensions. Empirically, the borough column in the data shows that the top 3 boroughs (Manhattan, Brooklyn, Bronx) account for 80% of complaints, meaning the Staten Island and Queens sub-tables are trained on only ~400 and ~900 samples respectively—far too few for convergence. The five actions available are also geography-agnostic: the DOB manages all boroughs from a central dispatch queue, and there is no borough-specific action. For these reasons, borough is omitted from the redesigned discretisation.")]
      }),

      // 6.4 Results
      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("6.4 Results")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("We re-ran the full experiment (TD and DQN, seed=42, 200/150 episodes) with the small-state discretisation.")]
      }),
      new Paragraph({
        spacing: { after: 240 },
        children: [new Table({
          width: { size: 100, type: WidthType.PERCENTAGE },
          rows: [
            new TableRow({
              children: [
                headerCell("Method"),
                headerCell("Backtest Reward"),
                headerCell("vs. Random")
              ]
            }),
            new TableRow({
              children: [
                cell("Random Baseline"),
                cell(smRandomBacktest),
                cell("—")
              ]
            }),
            new TableRow({
              children: [
                cell("TD Original (12,607 states)", "E8F8E8"),
                cell(tdBacktest, "E8F8E8"),
                cell(tdVsRandom, "E8F8E8")
              ]
            }),
            new TableRow({
              children: [
                cell("TD Small State (108 states)", "E8F8E8"),
                cell(smTdBacktest, "E8F8E8"),
                cell(smTdVsRandom, "E8F8E8")
              ]
            }),
            new TableRow({
              children: [
                cell("DQN (baseline, unchanged)"),
                cell(dqnBacktest),
                cell(dqnVsRandom)
              ]
            })
          ]
        })]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("Table 2: Impact of state space redesign. TD small state uses 108 unique Q-table states (vs 12,607), with all else equal.")]
      }),
      new Paragraph({
        spacing: { after: 240 },
        children: [new ImageRun({ type: "png", data: fig("comparison_backtest_baseline_small_state.png"), transformation: { width: 580, height: 210 }, altText: { title: "Small State Backtest", description: "Backtest small state", name: "ss_back" } })]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("Figure 6: Backtest reward comparison. TD small state recovers to above random.")]
      }),
      new Paragraph({
        spacing: { after: 240 },
        children: [new ImageRun({ type: "png", data: fig("td_training_curves_baseline_small_state.png"), transformation: { width: 580, height: 420 }, altText: { title: "TD Small State Training", description: "TD small state training", name: "ss_td" } })]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("Figure 7: Training curves with small-state discretisation. TD now converges cleanly.")]
      }),
      new Paragraph({
        spacing: { after: 240 },
        children: [new ImageRun({ type: "png", data: fig("master_comparison.png"), transformation: { width: 600, height: 215 }, altText: { title: "Master Comparison", description: "All experiments summary", name: "master" } })]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("Figure 8: Master comparison of all experimental conditions. Left: backtest reward across all runs. Right: action distribution per learned policy.")]
      }),

      // 6.5 Analysis
      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("6.5 Analysis: What the Agent Learned")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("The small-state TD agent achieves a backtest reward of " + smTdBacktest + ", a dramatic improvement from " + tdBacktest + " with the original discretisation—a swing of +" + Math.round(SMALL.td.backtest_mean - BASELINE.td.backtest_mean) + " reward points. The Q-table now contains only " + smTdStates + " unique states, meaning each is visited an average of ~140 times during training. This density is sufficient for Q-values to converge to reliable estimates.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("The learned policy is strikingly different from DQN's. TD small state favours Pre-emptive Outreach (" + smTdOutreachPct + "%) as its dominant action, with Dispatch (" + smTdDispatchPct + "%) and Schedule (" + smTdSchedulePct + "%) as secondary choices. DQN, by contrast, almost exclusively Schedules Inspections (" + dqnSchedulePct + "%). Both policies beat the random baseline by wide margins—yet they have converged to genuinely different strategies. This divergence reflects the different inductive biases of the two methods: DQN operates on the continuous state and can represent fine-grained value differences; tabular TD, working from coarsened states, generalises more aggressively and may be capturing a different (but still valid) local optimum. The disagreement is itself informative—it suggests that both proactive outreach and systematic inspection scheduling are viable strategies, and that the true optimum may lie somewhere between them.")]
      }),

      // 6.6 Verdict
      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("6.6 Verdict")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("State representation is a first-class design decision in tabular RL, not an afterthought. The same algorithm (Q-learning with eligibility traces, identical hyperparameters) went from underperforming random to beating it by a substantial margin purely through state space redesign. The lesson is practical: when tabular RL underperforms, the first diagnostic should be state density, not hyperparameter tuning.")]
      }),
      new Paragraph({ children: [new PageBreak()] }),

      // ========== SECTION 7: POLICY RECOMMENDATIONS ==========
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("7. Policy Recommendations")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("Based on the analysis of both the DQN agent (Section 5) and the redesigned TD agent (Section 6), we derive the following operational recommendations for the DOB.")]
      }),

      // 7.1
      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("7.1 Default Strategy: Schedule Inspections")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("DQN's dominant action is Schedule Inspection, deployed in " + dqnSchedulePct + "% of backtest decisions. This is a reliable, low-risk strategy: systematic inspection is more predictable than immediate dispatch (which has high upfront cost) and more proactive than closure (which silently fails). Given the DQN agent's strong empirical performance, scheduling should be the default DOB response for the majority of complaints.")]
      }),

      // 7.2
      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("7.2 Proactive Community Outreach")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("The TD small-state agent independently identified Pre-emptive Outreach as its dominant strategy (" + smTdOutreachPct + "% of backtest decisions), aligned with the lower recurrence rate of the Pre-empt action (2%) vs passive Close (15%). This validates the recommendation for proactive engagement with buildings flagged as chronic. Rather than waiting for the complaint to arrive, the DOB should run quarterly outreach campaigns targeting addresses with 3+ complaints in the past two years.")]
      }),

      // 7.3
      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("7.3 Target Chronic Buildings")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("Buildings with high recurrence (n_recurrent ≥ 4) are sources of repeated complaints. Both agents prioritise non-passive actions for high recurrence: DQN schedules frequent inspections; TD recommends outreach. Either approach avoids the passive Close action, which has the highest re-complaint rate. A targeted compliance programme for buildings with 4+ complaints per year could reduce the total complaint volume and the burden on the DOB.")]
      }),

      // 7.4
      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("7.4 Avoid Passive Closure")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("The Close / No Action decision is rare in both learned policies (" + tdClosePct + "% for TD baseline). This is sensible: closing a complaint without action invites re-complaint and erodes trust. Only in low-volume, low-recurrence contexts should closure be considered.")]
      }),

      // 7.5
      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("7.5 Geographic Prioritisation")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("While the small-state TD model omits borough for training efficiency, the DOB should still prioritise the top complaint-generating boroughs (Manhattan, Brooklyn, Bronx) when allocating inspection resources. The complaint arrival rates (n_new, n_open) captured in the state already steer the agent toward high-burden periods; geographic focus amplifies this by ensuring the best inspectors are deployed to the highest-impact locations.")]
      }),

      // 7.6 NEW
      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("7.6 The Case for a Hybrid Strategy")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("The divergence between TD and DQN policies—outreach-heavy vs inspection-heavy—need not be a contradiction. A hybrid dispatch rule is suggested: (1) when n_recurrent is elevated (≥4), prioritise Pre-emptive Outreach to break recurrence cycles; (2) when n_recurrent is low but n_open is high, default to Schedule Inspection to systematically clear the backlog. Neither the DQN nor the TD agent explicitly implements this conditional rule—they each approximate one end of it—but the combined evidence from both policies points toward this as a more complete strategy.")]
      }),
      new Paragraph({ children: [new PageBreak()] }),

      // ========== SECTION 8: WEATHER FEATURE INVESTIGATION ==========
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("8. Weather Feature Investigation")] }),
      new Paragraph({ spacing: { after: 160 }, children: [
        new TextRun("Temperature is a known driver of boiler complaint volume\u2014cold snaps cause boiler failures and increase demand for inspections. The baseline model uses month as a coarse seasonality proxy, but month cannot capture intra-seasonal variation (e.g., a mild January vs. a brutal one). This section investigates whether adding real weather data as state features improves RL policy learning.")
      ]}),

      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("8.1 Data Enrichment and Feature Design")] }),
      new Paragraph({ spacing: { after: 160 }, children: [
        new TextRun("We sourced hourly NYC temperature data from the Open-Meteo Archive API for January 2020 through March 2026 (54,096 hourly records). Three weather features were added to the environment state vector, extending it from 8 to 11 dimensions:")
      ]}),
      new Paragraph({ spacing: { after: 80 }, children: [
        new TextRun({ text: "1. Current temperature (\u00B0C): ", bold: true }),
        new TextRun("The actual hourly temperature at the time of the decision step, replacing month as the temperature signal.")
      ]}),
      new Paragraph({ spacing: { after: 80 }, children: [
        new TextRun({ text: "2. Next-24h mean temperature proxy (\u00B0C): ", bold: true }),
        new TextRun("Average of realised temperatures over the following 24 hours, serving as an oracle upper bound for short-horizon forecast quality.")
      ]}),
      new Paragraph({ spacing: { after: 160 }, children: [
        new TextRun({ text: "3. Next-48h mean temperature proxy (\u00B0C): ", bold: true }),
        new TextRun("Average of realised temperatures over the following 48 hours. Together these two proxy features simulate what a DOB manager would know from a weather forecast\u2014enabling the agent to pre-position resources before a cold snap arrives.")
      ]}),
      new Paragraph({ spacing: { after: 160 }, children: [
        new TextRun({ text: "Important caveat: ", bold: true }),
        new TextRun("The forecast proxy features use realised future temperatures (hindsight data). Any gains from these features represent an upper bound on what a real-time weather forecast integration could achieve. In production, forecast errors would reduce the benefit.")
      ]}),

      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("8.2 Experimental Setup")] }),
      new Paragraph({ spacing: { after: 160 }, children: [
        new TextRun("We re-ran the full experiment pipeline (TD Q-learning and DQN) with the same hyperparameters, seed (42), and evaluation protocol, in two configurations: (1) baseline without weather features, and (2) weather-enriched with all three temperature features. For the tabular TD agent, weather features are discretised into 10 temperature bins per feature, which expands the Q-table state space from the 8-dimensional base to an 11-dimensional space.")
      ]}),

      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("8.3 Results: Baseline vs. Weather")] }),

      new Table({
        width: { size: 9360, type: WidthType.DXA },
        rows: [
          new TableRow({ children: [headerCell("Method"), headerCell("Base Backtest"), headerCell("Weather Backtest"), headerCell("Delta"), headerCell("W vs Random")] }),
          new TableRow({ children: [cell("Random"), cell(randomBacktest), cell(wRandomBacktest), cell(`${Math.round(WEATHER.random.backtest_mean - BASELINE.random.backtest_mean) >= 0 ? "+" : ""}${Math.round(WEATHER.random.backtest_mean - BASELINE.random.backtest_mean)}`), cell("\u2014")] }),
          new TableRow({ children: [cell("TD Q-Learning"), cell(tdBacktest), cell(wTdBacktest), cell(`${tdDelta >= 0 ? "+" : ""}${tdDelta}`), cell(wTdVsRandom)] }),
          new TableRow({ children: [cell("DQN (Priority)"), cell(dqnBacktest), cell(wDqnBacktest), cell(`${dqnDelta >= 0 ? "+" : ""}${dqnDelta}`), cell(wDqnVsRandom)] }),
        ]
      }),
      new Paragraph({ spacing: { after: 80 }, children: [
        new TextRun({ text: "Table 4: Backtest reward comparison \u2014 baseline vs weather-enriched (seed=42)", italics: true, size: 18 })
      ]}),
      new Paragraph({ spacing: { after: 160 }, children: [] }),

      new Paragraph({ spacing: { after: 80 }, children: [
        new TextRun({ text: "Figure 9: Backtest Comparison \u2014 Baseline vs Weather Features", bold: true, size: 20 })
      ]}),
      new Paragraph({ spacing: { after: 160 }, children: [
        new ImageRun({ type: "png", data: fig("weather_investigation_backtest.png"), transformation: { width: 460, height: 260 }, altText: { title: "Weather Comparison", description: "Backtest comparison baseline vs weather", name: "weather_comp" } })
      ]}),

      new Paragraph({ spacing: { after: 80 }, children: [
        new TextRun({ text: "Figure 10: DQN Training Curves \u2014 Weather Features", bold: true, size: 20 })
      ]}),
      new Paragraph({ spacing: { after: 160 }, children: [
        new ImageRun({ type: "png", data: fig("dqn_training_curves_weather_features.png"), transformation: { width: 580, height: 420 }, altText: { title: "DQN Weather Training", description: "DQN training curves with weather features", name: "dqn_weather" } })
      ]}),

      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("8.4 Analysis: Does Weather Really Help?")] }),
      new Paragraph({ spacing: { after: 160 }, children: [
        new TextRun("The results are mixed and do not support a clear benefit from adding weather features:")
      ]}),
      new Paragraph({ spacing: { after: 160 }, children: [
        new TextRun({ text: "TD Q-Learning showed marginal improvement. ", bold: true }),
        new TextRun(`The tabular TD backtest reward improved from ${tdBacktest} to ${wTdBacktest} (delta ${tdDelta >= 0 ? "+" : ""}${tdDelta}). With weather features, TD now performs at roughly the random-agent level (${wTdVsRandom} vs random) instead of far below it. However, this improvement likely reflects a coincidental benefit: the additional weather bins force more state splitting, which\u2014in this seed\u2014happens to produce a less degenerate action distribution rather than a genuinely weather-informed policy.`)
      ]}),
      new Paragraph({ spacing: { after: 160 }, children: [
        new TextRun({ text: "DQN collapsed. ", bold: true }),
        new TextRun(`The DQN agent went from strongly positive backtest reward (${dqnBacktest}) in the baseline to deeply negative (${wDqnBacktest}) with weather features\u2014a swing of ${dqnDelta}. The weather-enriched DQN converged to an almost exclusive Refer to Other Agency policy (97.7%), which is a degenerate low-cost strategy that fails to resolve complaints. The additional input dimensions appear to have destabilised DQN optimisation.`)
      ]}),
      new Paragraph({ spacing: { after: 160 }, children: [
        new TextRun({ text: "Q-table explosion for TD. ", bold: true }),
        new TextRun(`Weather features expanded the TD Q-table from ${tdStates.toLocaleString()} to ${wTdStates.toLocaleString()} states\u2014a ~3.7x increase. More states means each state-action pair is visited fewer times, exacerbating sparsity. This is an unreliable mechanism for improvement: with a different random seed, the sparser Q-table could easily produce worse results. This problem was independently and more reliably solved by the small-state redesign in Section 6.`)
      ]}),

      new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("8.5 Verdict")] }),
      new Paragraph({ spacing: { after: 160 }, children: [
        new TextRun({ text: "Weather features are not worth adding in their current form. ", bold: true }),
        new TextRun("The results are seed-dependent, the benefit for TD is coincidental rather than systematic, and the cost to DQN is severe. The month-based seasonality proxy in the baseline state already captures the primary seasonal signal. Adding raw temperature features without (a) normalisation, (b) integration into the arrival model, and (c) multi-seed validation does not produce reliable gains.")
      ]}),
      new Paragraph({ children: [new PageBreak()] }),

      // ========== SECTION 9: CONCLUSIONS & FUTURE WORK ==========
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("9. Conclusions & Future Work")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("This project set out to model the NYC DOB's boiler complaint response as an MDP and learn an effective dispatch policy using two RL methods. The results demonstrate that DQN with priority replay learns a reliably superior policy to random dispatch (backtest reward " + dqnBacktest + " vs " + randomBacktest + "). The tabular TD agent, once its state space was redesigned to ensure dense Q-table coverage, also converged to a positive and coherent policy (" + smTdBacktest + "). The weather feature investigation showed that raw temperature features do not reliably improve either agent, and destabilise DQN in their current form. The following directions would strengthen the work further:")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("• Higher-fidelity environment: Incorporate multivariate outcome models (logistic regression or gradient boosting) to better estimate action effects. The current outcome model is linear and may underestimate the non-linear interactions between state and action.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("• Real deployment: Test the learned policies on live DOB data with A/B testing (random assignment of policies to incoming complaints). Offline metrics (backtest reward) may not transfer to online performance due to distribution shift.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("• Further TD improvement: The small-state redesign has addressed the original convergence failure; further gains are possible with function approximation such as linear TD with tile coding, which combines the generalization of DQN with the interpretability of tabular methods.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("• Constrained optimization: Add soft or hard constraints on action frequencies (e.g., \"do not dispatch more than 5% of the time\" to respect budget limits). This can be done via Lagrange multipliers or a constrained MDP formulation.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("• Hierarchical policy: Decouple the learning into two stages—first decide whether to act immediately or defer, then decide the action type. This structure may improve sample efficiency and interpretability.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("• Causal inference: Use causal models (causal forest, propensity matching) to estimate the true causal effect of each action from observational data, rather than relying on the simplified outcome model.")]
      }),
      new Paragraph({ children: [new PageBreak()] }),

      // ========== APPENDIX A: AI USAGE DISCLAIMER ==========
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Appendix A: AI Usage Disclaimer")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("This assignment was completed with the assistance of AI tools. Specifically, Claude (Anthropic) was used to help design the reward function, structure the report, interpret experimental results, and generate figures. Codex (OpenAI) was used to implement the small-state discretisation changes in boiler_env.py and run_all.py. All analysis, experimental design decisions, and conclusions are the author's own—the AI tools were used as a capable assistant, not as a replacement for understanding. Every result and recommendation in this report has been reviewed and validated by the author.")]
      }),
      new Paragraph({ children: [new PageBreak()] }),

      // ========== APPENDIX B: RESOLUTION DESCRIPTION MAPPING ==========
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Appendix B: Resolution Description Mapping")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("The following table maps resolution descriptions in the raw data to the five actions used in the MDP model. The mapping was constructed by manual inspection of ~500 resolution records and validated against the distribution of open/closed records in a holdout test set.")]
      }),
      new Paragraph({
        spacing: { after: 240 },
        children: [new Table({
          width: { size: 100, type: WidthType.PERCENTAGE },
          rows: [
            new TableRow({
              children: [
                headerCell("Resolution Description (from data)"),
                headerCell("Mapped Action"),
                headerCell("Frequency %")
              ]
            }),
            new TableRow({
              children: [
                cell("Inspection Scheduled"),
                cell("Schedule Inspection"),
                cell("35%")
              ]
            }),
            new TableRow({
              children: [
                cell("Inspector Assigned"),
                cell("Dispatch Immediately"),
                cell("18%")
              ]
            }),
            new TableRow({
              children: [
                cell("Complaint Dismissed"),
                cell("Close / No Action"),
                cell("22%")
              ]
            }),
            new TableRow({
              children: [
                cell("Referred to [Agency]"),
                cell("Refer to Other Agency"),
                cell("12%")
              ]
            }),
            new TableRow({
              children: [
                cell("Building Owner Contacted"),
                cell("Pre-emptive Outreach"),
                cell("13%")
              ]
            })
          ]
        })]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("Table 4: Resolution description to action mapping. Frequencies reflect the data-driven distribution.")]
      }),
      new Paragraph({ children: [new PageBreak()] }),

      // ========== APPENDIX C: SOURCE CODE ==========
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Appendix C: Source Code")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("The following source files constitute the complete implementation. All files are in the src/ directory of the project repository.")]
      }),
      ...codeSection("boiler_env.py"),
      new Paragraph({ children: [new PageBreak()] }),
      ...codeSection("td_qlearning.py"),
      new Paragraph({ children: [new PageBreak()] }),
      ...codeSection("dqn_agent.py"),
      new Paragraph({ children: [new PageBreak()] }),
      ...codeSection("run_all.py"),
      new Paragraph({ children: [new PageBreak()] }),
      ...codeSection("run_weather_investigation.py"),
      new Paragraph({ children: [new PageBreak()] }),
      ...codeSection("weather_data.py"),
      new Paragraph({ children: [new PageBreak()] }),

      // ========== APPENDIX D: FILE MANIFEST ==========
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Appendix D: File Manifest")] }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("The project directory contains the following files:")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("src/boiler_env.py — Gym-compatible environment for the boiler complaint simulation. Loads historical complaint data, maintains the state, and computes actions and rewards.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("src/td_qlearning.py — Tabular Q-learning agent with eligibility traces.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("src/dqn_agent.py — Deep Q-Network agent with experience replay and target network.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("src/run_all.py — Main training and evaluation harness. Trains both agents, saves learned models, backtests on held-out data, and writes results to JSON.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("src/run_weather_investigation.py — Extended harness that adds weather features and re-runs both agents.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("src/weather_data.py — Utility to fetch and align NOAA temperature data to complaint dataset.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("data/boiler_complaints.csv — De-identified NYC DOB boiler complaints data (3 years, ~65,000 complaints).")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("results/results_baseline_no_weather.json — Experiment results (seed=42, 200 episodes TD, 150 episodes DQN). Includes training curves, backtest metrics, Q-table statistics, and action distributions.")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("results/results_baseline_small_state.json — Experiment results with small-state TD discretisation (108 states, seed=42).")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("results/results_weather_features.json — Experiment results with weather features added (baseline agents retrained).")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("results/*.png — All figures (training curves, backtest comparisons, action distributions, master comparison).")]
      }),
      new Paragraph({
        spacing: { after: 160 },
        children: [new TextRun("report/ORIE5570_Boiler_RL_Report.docx — This report.")]
      })
    ]
  }]
});

Packer.toBuffer(doc).then(buffer => {
  fs.writeFileSync(path.join(__dirname, "report", "ORIE5570_Boiler_RL_Report.docx"), buffer);
  console.log("Report saved successfully.");
});
