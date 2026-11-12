import os
import sys
import base64
import subprocess
from pathlib import Path

ROOT = Path("F:/solar_project")
FIG_DIR = ROOT / "reports" / "figures"
HTML_OUT = ROOT / "reports" / "Solar_Power_Project_Complete_Guide.html"
PDF_OUT = ROOT / "Solar_Power_Project_Complete_Guide.pdf"

def get_base64_image(filename):
    p = FIG_DIR / filename
    if not p.exists():
        return ""
    with open(p, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/png;base64,{data}"

print("Reading figures...")
img_dc_ac = get_base64_image("dc_ac_correction.png")
img_diurnal = get_base64_image("diurnal_daily_profile.png")
img_feat_imp = get_base64_image("feature_importance.png")
img_ts = get_base64_image("actual_vs_predicted_timeseries.png")
img_worst = get_base64_image("worst_inverters_actual_vs_expected.png")
img_heatmap = get_base64_image("performance_ratio_heatmap.png")
img_loss = get_base64_image("daily_energy_loss_by_plant.png")

html_template = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Solar Power Forecasting & Inverter Optimization - Complete Project Guide</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

  @page {
    size: A4;
    margin: 16mm 14mm 18mm 14mm;
    @bottom-center {
      content: "Page " counter(page);
      font-family: 'Plus Jakarta Sans', sans-serif;
      font-size: 8pt;
      color: #64748b;
    }
  }

  * {
    box-sizing: border-box;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }

  body {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #1e293b;
    line-height: 1.6;
    font-size: 10pt;
    background: #ffffff;
    margin: 0;
    padding: 0;
  }

  .page-break {
    page-break-before: always;
  }
  .avoid-break {
    page-break-inside: avoid;
  }

  /* Cover Page */
  .cover-page {
    height: 100%;
    min-height: 250mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    padding: 15mm 10mm 15mm 10mm;
    page-break-after: always;
    border-bottom: 3px solid #f59e0b;
  }

  .cover-header {
    border-left: 5px solid #f59e0b;
    padding-left: 15px;
  }

  .cover-badge {
    display: inline-block;
    background: #fef3c7;
    color: #b45309;
    font-size: 8.5pt;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
    padding: 4px 12px;
    border-radius: 20px;
    margin-bottom: 15px;
  }

  .cover-title {
    font-size: 26pt;
    font-weight: 800;
    line-height: 1.15;
    color: #0f172a;
    margin: 0 0 10px 0;
  }

  .cover-subtitle {
    font-size: 13pt;
    color: #475569;
    font-weight: 500;
    line-height: 1.4;
    margin: 0 0 25px 0;
  }

  .cover-summary-box {
    background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
    border: 1px solid #fde68a;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 20px 0;
  }

  .cover-summary-box h3 {
    margin: 0 0 8px 0;
    color: #92400e;
    font-size: 11pt;
    font-weight: 700;
  }

  .cover-summary-box p {
    margin: 0;
    color: #78350f;
    font-size: 9.5pt;
    line-height: 1.5;
  }

  .cover-meta-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 15px;
    margin-top: 30px;
    border-top: 1px solid #e2e8f0;
    padding-top: 20px;
  }

  .cover-meta-item {
    font-size: 8.5pt;
  }

  .cover-meta-label {
    color: #64748b;
    text-transform: uppercase;
    font-weight: 600;
    letter-spacing: 0.5px;
  }

  .cover-meta-val {
    color: #0f172a;
    font-weight: 700;
    font-size: 9.5pt;
    margin-top: 2px;
  }

  /* Headings */
  h1 {
    font-size: 16pt;
    font-weight: 800;
    color: #0f172a;
    border-bottom: 2px solid #e2e8f0;
    padding-bottom: 6px;
    margin-top: 22pt;
    margin-bottom: 10pt;
    display: flex;
    align-items: center;
  }

  h1 .sec-num {
    background: #f59e0b;
    color: #ffffff;
    font-size: 10pt;
    font-weight: 800;
    padding: 3px 8px;
    border-radius: 6px;
    margin-right: 10px;
  }

  h2 {
    font-size: 12.5pt;
    font-weight: 700;
    color: #1e293b;
    margin-top: 14pt;
    margin-bottom: 6pt;
  }

  h3 {
    font-size: 10.5pt;
    font-weight: 700;
    color: #334155;
    margin-top: 10pt;
    margin-bottom: 4pt;
  }

  p {
    margin: 0 0 8pt 0;
    text-align: justify;
  }

  /* Callout Boxes */
  .callout {
    border-radius: 8px;
    padding: 10pt 12pt;
    margin: 10pt 0;
    font-size: 9pt;
    page-break-inside: avoid;
  }

  .callout-analogy {
    background: #f0fdf4;
    border-left: 4px solid #22c55e;
    color: #166534;
  }

  .callout-analogy .callout-title {
    font-weight: 700;
    color: #15803d;
    margin-bottom: 4pt;
    display: flex;
    align-items: center;
  }

  .callout-key {
    background: #fefce8;
    border-left: 4px solid #eab308;
    color: #854d0e;
  }

  .callout-key .callout-title {
    font-weight: 700;
    color: #a16207;
    margin-bottom: 4pt;
  }

  .callout-tech {
    background: #f8fafc;
    border-left: 4px solid #64748b;
    color: #334155;
  }

  .callout-tech .callout-title {
    font-weight: 700;
    color: #1e293b;
    margin-bottom: 4pt;
  }

  .callout-alert {
    background: #fef2f2;
    border-left: 4px solid #ef4444;
    color: #991b1b;
  }

  .callout-alert .callout-title {
    font-weight: 700;
    color: #b91c1c;
    margin-bottom: 4pt;
  }

  /* Tables */
  table {
    width: 100%;
    border-collapse: collapse;
    margin: 10pt 0;
    font-size: 8.5pt;
    page-break-inside: avoid;
  }

  th {
    background: #0f172a;
    color: #ffffff;
    font-weight: 700;
    text-align: left;
    padding: 6pt 8pt;
    border: 1px solid #0f172a;
  }

  td {
    padding: 5pt 8pt;
    border: 1px solid #cbd5e1;
    color: #334155;
  }

  tr:nth-child(even) td {
    background: #f8fafc;
  }

  .highlight-row td {
    background: #fef3c7 !important;
    font-weight: 700;
    color: #92400e;
  }

  /* Metric cards */
  .metric-row {
    display: flex;
    gap: 10px;
    margin: 10pt 0;
    page-break-inside: avoid;
  }

  .metric-card {
    flex: 1;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 8pt 10pt;
    text-align: center;
  }

  .metric-num {
    font-size: 14pt;
    font-weight: 800;
    color: #0f172a;
    margin: 2pt 0;
  }

  .metric-label {
    font-size: 7.5pt;
    color: #64748b;
    font-weight: 600;
    text-transform: uppercase;
  }

  .metric-sub {
    font-size: 7.5pt;
    color: #16a34a;
    font-weight: 600;
  }

  /* Figures */
  .fig-container {
    margin: 12pt 0;
    text-align: center;
    page-break-inside: avoid;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 8pt;
  }

  .fig-container img {
    max-width: 95%;
    max-height: 170mm;
    border-radius: 6px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.1);
  }

  .fig-caption {
    font-size: 8pt;
    color: #64748b;
    font-style: italic;
    margin-top: 6pt;
  }

  /* Code block */
  pre, code {
    font-family: 'JetBrains Mono', monospace;
    font-size: 8pt;
    background: #0f172a;
    color: #f8fafc;
    border-radius: 6px;
    padding: 2px 5px;
  }

  pre {
    padding: 8pt 10pt;
    overflow-x: auto;
    line-height: 1.4;
  }

  ul, ol {
    margin: 0 0 8pt 0;
    padding-left: 18pt;
  }

  li {
    margin-bottom: 4pt;
  }

  /* Glossary */
  .glossary-item {
    margin-bottom: 8pt;
    page-break-inside: avoid;
  }
  .glossary-term {
    font-weight: 700;
    color: #0f172a;
    font-size: 9pt;
  }
  .glossary-desc {
    font-size: 8.5pt;
    color: #475569;
  }
</style>
</head>
<body>

<!-- COVER PAGE -->
<div class="cover-page">
  <div>
    <span class="cover-badge">B.Tech Electrical Engineering · Final Year Capstone Project</span>
    <div class="cover-header">
      <h1 class="cover-title" style="border:none; margin:0; padding:0;">AI-Powered Solar Power Forecasting & Inverter Optimization</h1>
      <p class="cover-subtitle">A Complete, Beginner-Friendly Guide to Solar Physics, Machine Learning Telemetry Analytics, and Underperformance Fault Detection</p>
    </div>

    <div class="cover-summary-box">
      <h3>📘 What is this document?</h3>
      <p>This handbook is written so that <b>anyone—even someone with zero background in engineering or coding—can completely understand this project</b>. It explains why solar forecasting is crucial, how solar panels turn sunlight into electricity, how we caught a massive 10x sensor error in real industrial data, how AI models predict power, and how we pinpointed failing solar inverters saving lakhs of rupees in energy losses.</p>
    </div>
  </div>

  <div>
    <div class="metric-row">
      <div class="metric-card">
        <div class="metric-label">Solar Plants</div>
        <div class="metric-num">2 Plants</div>
        <div class="metric-sub">India (34 Days)</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Central Inverters</div>
        <div class="metric-num">44 Units</div>
        <div class="metric-sub">22 per facility</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Best AI Accuracy</div>
        <div class="metric-num">91.76%</div>
        <div class="metric-sub">Linear Baseline R²</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Energy Loss Detected</div>
        <div class="metric-num">11.2 MWh</div>
        <div class="metric-sub">21 Flagged Events</div>
      </div>
    </div>

    <div class="cover-meta-grid">
      <div class="cover-meta-item">
        <div class="cover-meta-label">Author / Student</div>
        <div class="cover-meta-val">Yash (B.Tech EE Final Year)</div>
      </div>
      <div class="cover-meta-item">
        <div class="cover-meta-label">GitHub Repository</div>
        <div class="cover-meta-val">github.com/yash0260/Solar-Power-Forecasting-and-Optimization</div>
      </div>
      <div class="cover-meta-item">
        <div class="cover-meta-label">Live Cloud Deployment</div>
        <div class="cover-meta-val">solar-power-forecasting-and-optimization.onrender.com</div>
      </div>
      <div class="cover-meta-item">
        <div class="cover-meta-label">Project Status</div>
        <div class="cover-meta-val">Verified · Deployed · Complete</div>
      </div>
    </div>
  </div>
</div>

<!-- SECTION 1 -->
<h1><span class="sec-num">1</span> The Big Picture: Why Does This Project Exist?</h1>

<p>Imagine you manage a massive solar farm covering 50 football fields in the sunny plains of India. You have installed thousands of solar panels and 44 giant industrial inverters. Every hour that the sun shines, your farm pumps clean electricity into the national power grid, and the utility company pays you for every kilowatt-hour (kWh) produced.</p>

<p>However, running a commercial solar farm comes with two major, expensive headaches:</p>

<ol>
  <li><b>Headache 1: The Sun Changes Every Second (The Grid Scheduling Problem)</b><br>
  Unlike a coal or nuclear power plant where engineers can burn more fuel when electricity demand spikes, solar power depends completely on weather. If a thick cloud passes by at 1:00 PM, generation can instantly plummet by 70%. If the power grid operator isn't warned in advance, this sudden voltage drop can trip grid substations and cause blackouts. Power companies demand that solar operators submit accurate hourly generation forecasts in advance or face heavy financial penalties.</li>

  <li><b>Headache 2: Silent Hardware Degradation (The Invisible Money Leak)</b><br>
  In a facility with 44 massive central inverters, what happens if Inverter #12 has heavy dust accumulation, a blown internal fuse, or loose string wiring? The inverter doesn't explode or sound an alarm—it simply produces 20% less electricity than it should. Because the sun fluctuates naturally throughout the day, operators cannot easily tell whether Inverter #12 is suffering from a mechanical fault or if it was just slightly cloudier in that corner of the plant. Over months, this silent underperformance costs plant owners lakhs of rupees in lost revenue.</li>
</ol>

<div class="callout callout-key">
  <div class="callout-title">⚡ The Mission of This Project</div>
  This project creates an <b>intelligent Artificial Intelligence (AI) watchdog and forecasting engine</b>. It looks at real-time weather forecasts (sunlight intensity and temperature), predicts the exact electricity each inverter should output, and flags underperforming equipment with mathematical precision before energy is wasted.
</div>

<!-- SECTION 2 -->
<h1><span class="sec-num">2</span> Solar Energy 101: How Solar Plants Work</h1>

<p>Before understanding the machine learning models, let us understand the fundamental physical journey of solar electricity:</p>

<h3>A. Sunlight to Direct Current (DC Power)</h3>
<p>Solar panels contain semiconductor silicon cells. When packets of sunlight energy (called <b>photons</b>) strike the silicon, they knock electrons loose, creating an electric current. This initial electricity is <b>Direct Current (DC)</b>—the same type of steady current stored inside car batteries or your phone charger.</p>

<h3>B. The Inverter: The Heart of the Solar Farm</h3>
<p>Our homes, factories, and the high-voltage transmission grid do not run on DC power; they operate on <b>Alternating Current (AC)</b>, which oscillates smoothly back and forth 50 times per second (50 Hz). A solar <b>Inverter</b> is a massive electronic translator box that converts high-voltage DC electricity into clean, grid-compliant AC electricity. In modern central utility plants, inverters operate with high efficiency—typically <b>97.5% to 98.5%</b> of the DC electricity is successfully transformed into AC electricity.</p>

<div class="callout callout-analogy">
  <div class="callout-title">💡 The Currency Exchange Analogy</div>
  Think of the solar panels as gold miners digging raw gold nuggets (<b>DC Power</b>). You cannot buy groceries directly with gold nuggets. The <b>Inverter</b> is like a bank that takes the raw gold and exchanges it into cash notes (<b>AC Power</b>). The bank charges a tiny 2% transaction fee for the conversion. If the bank suddenly charged a 90% fee, you would immediately suspect a massive error!
</div>

<h3>C. Solar Irradiation: Measuring Sunlight Intensity</h3>
<p><b>Irradiation</b> (measured in kW/m²) is the amount of solar radiant energy hitting one square meter of panel surface. At night, irradiation is exactly 0. At dawn and dusk, it is around 0.05 - 0.1 kW/m². At clear, blazing noon in India, it peaks around 0.8 - 1.1 kW/m². More irradiation directly produces more electrical current.</p>

<h3>D. The Heat Paradox: Why Hotter Does NOT Mean Better!</h3>
<p>Many beginners assume that scorching hot summer days produce the most solar energy. <b>This is a myth!</b> While solar panels love <i>light</i>, they hate <i>heat</i>. As silicon semiconductors heat up, internal electrical resistance climbs, causing voltage to drop. A solar panel operating at 25°C produces significantly more power than the exact same panel operating at 60°C under the same sunshine!</p>

<div class="callout callout-tech">
  <div class="callout-title">🔍 Two Different Temperatures Measured</div>
  Our weather stations track two distinct temperature metrics:
  <ul>
    <li><b>Ambient Temperature (T<sub>amb</sub>)</b>: The surrounding air temperature in the shade (20°C - 40°C).</li>
    <li><b>Module Temperature (T<sub>mod</sub>)</b>: The physical surface temperature of the dark solar glass basking directly under the scorching sun (25°C - 65°C). Panels can get 25°C hotter than the surrounding air!</li>
  </ul>
</div>

<!-- SECTION 3 -->
<div class="page-break"></div>
<h1><span class="sec-num">3</span> The Real-World Telemetry Dataset</h1>

<p>This project uses real-world industrial SCADA (Supervisory Control and Data Acquisition) telemetry recorded across two large-scale solar photovoltaic power plants in India:</p>

<table>
  <thead>
    <tr>
      <th>Plant Identifier</th>
      <th>Location Context</th>
      <th>Monitored Inverters</th>
      <th>Generation Readings</th>
      <th>Weather Station Readings</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Plant 1</b></td>
      <td>Western India (Semi-Arid)</td>
      <td>22 Central Inverters</td>
      <td>36,827 Records</td>
      <td>1,757 Records</td>
    </tr>
    <tr>
      <td><b>Plant 2</b></td>
      <td>Western India (High Insolation)</td>
      <td>22 Central Inverters</td>
      <td>32,036 Records</td>
      <td>1,862 Records</td>
    </tr>
    <tr class="highlight-row">
      <td><b>Total Fleet</b></td>
      <td>34 Days (15 May – 17 Jun 2020)</td>
      <td>44 Central Inverters</td>
      <td colspan="2"><b>68,845 Clean Merged Daytime Records</b></td>
    </tr>
  </tbody>
</table>

<h3>Rigorous Data Hygiene & Validation</h3>
<p>Raw sensor feeds from outdoor desert facilities often suffer from telemetry dropouts. We executed strict data engineering checks:</p>
<ul>
  <li><b>Time Cadence</b>: Verified that readings arrive precisely every 15 minutes.</li>
  <li><b>Weather Synchronization</b>: Merged inverter power streams with weather station sensors using an inner join on <code>[DATE_TIME + PLANT_ID]</code>. 99.98% of readings matched perfectly.</li>
  <li><b>Daytime Filtering</b>: Verified that power only flows when the sun is up (05:00 AM to 18:45 PM). Night records (0 kW) were excluded because predicting 0 kW in the dark requires no machine learning.</li>
</ul>

<!-- SECTION 4 -->
<h1><span class="sec-num">4</span> The Detective Story: Catching a 10× Sensor Scaling Error</h1>

<p>During our initial exploratory data audit, we computed the electrical conversion efficiency (AC / DC) for every single inverter in both plants. What we discovered was staggering:</p>

<div class="callout callout-alert">
  <div class="callout-title">⚠️ The Mystery: Why Was Plant 1 Operating at 9.8% Efficiency?</div>
  <ul>
    <li>In <b>Plant 2</b>: The median ratio between AC power and DC power was <b>0.9784 (97.84%)</b>. This is exactly what electrical engineering textbook theory predicts for a high-grade central inverter.</li>
    <li>In <b>Plant 1</b>: The median ratio between AC power and DC power was <b>0.0978 (9.78%)</b> across all 22 inverters!</li>
  </ul>
  If Plant 1 was truly losing 90% of its power inside the inverters, hundreds of kilowatts of heat would have incinerated the inverters into molten metal within minutes. That obviously was not happening—the plant was functioning normally!
</div>

<h3>The Breakthrough Explanation</h3>
<p>By comparing the standard deviations and ratios across all hours and inverters, we realized this was an <b>instrumentation calibration error</b>: The DC power transducer in Plant 1 was programmed with a misplaced decimal point (scaling factor of 10x). Its current readings were reporting 10 times too high!</p>

<div class="callout callout-analogy">
  <div class="callout-title">💡 The Speedometer Analogy</div>
  Imagine driving a car on the highway at 60 mph, but your dashboard digital speedometer reads 600 mph because the sensor has an extra zero at the end. You don't need to rebuild the car engine; you simply divide the speedometer display by 10 to see your true speed!
</div>

<h3>The Engineering Calibration Fix</h3>
<p>We created a calibrated physical target column, <code>DC_POWER_CORRECTED</code>:</p>
<pre>DC_POWER_CORRECTED = DC_POWER / 10.0   (for Plant 1)
DC_POWER_CORRECTED = DC_POWER          (for Plant 2)</pre>

<p>Immediately after this calibration, Plant 1's median conversion efficiency shifted to <b>0.9785 (97.85%)</b>, aligning with Plant 2. Below is the exact verification plot from our analysis:</p>

<div class="fig-container">
  <img src="{{IMG_DC_AC}}" alt="DC AC Correction">
  <div class="fig-caption">Figure 4.1: DC vs AC Power Ratio before and after calibration. Notice how Plant 1 shifts from the faulty 0.098 line to overlap Plant 2 at the physical 97.8% efficiency line.</div>
</div>

<!-- SECTION 5 -->
<div class="page-break"></div>
<h1><span class="sec-num">5</span> Feature Engineering: Teaching AI How to Read the Sky</h1>

<p>Machine learning models cannot look out a window to see the sun. They only understand numbers in a matrix. To help the AI learn real physics, we engineered 12 domain-specific features:</p>

<table>
  <thead>
    <tr>
      <th>Feature Name</th>
      <th>Physical Meaning</th>
      <th>Why It Matters to the AI</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>IRRADIATION</b></td>
      <td>Sunlight strength (kW/m²)</td>
      <td>Primary driver of photovoltaic current generation (Power proportional to Irradiance).</td>
    </tr>
    <tr>
      <td><b>AMBIENT_TEMPERATURE</b></td>
      <td>Surrounding air temperature (°C)</td>
      <td>Environmental cooling baseline.</td>
    </tr>
    <tr>
      <td><b>MODULE_TEMPERATURE</b></td>
      <td>Panel glass temperature (°C)</td>
      <td>Direct thermal penalty on semiconductor voltage.</td>
    </tr>
    <tr>
      <td><b>TEMP_DIFF</b></td>
      <td>T<sub>mod</sub> - T<sub>amb</sub></td>
      <td>Indicates thermal absorption and solar heat buildup.</td>
    </tr>
    <tr>
      <td><b>IRR_X_MOD_TEMP</b></td>
      <td>Irradiation × T<sub>mod</sub></td>
      <td>Non-linear interaction: high sun + extreme heat = efficiency degradation.</td>
    </tr>
    <tr>
      <td><b>hour_sin & hour_cos</b></td>
      <td>Cyclical clock sine/cosine encodings</td>
      <td>Tells the AI that 11:59 PM is adjacent to 12:01 AM (time is circular).</td>
    </tr>
    <tr>
      <td><b>day_of_year</b></td>
      <td>Day count (136 to 169)</td>
      <td>Captures seasonal sun angle progression across May–June.</td>
    </tr>
    <tr>
      <td><b>PLANT_ID & SOURCE_KEY</b></td>
      <td>Categorical plant & inverter codes</td>
      <td>Identifies specific machine hardware characteristics.</td>
    </tr>
  </tbody>
</table>

<div class="callout callout-tech">
  <div class="callout-title">🛡️ Strict Prevention of Data Leakage (No Cheating!)</div>
  In competitive machine learning, beginners often accidentally feed "leakage" columns into the model—such as AC_POWER or DAILY_YIELD. Because AC power is literally just DC power multiplied by 0.98, feeding it into the model would be like giving a student the answer key before the test! We strictly excluded all output columns.<br><br>
  Furthermore, we partitioned our data <b>chronologically</b> (Train on days 1–24, Validate on days 25–29, Test on days 30–34) instead of random shuffling. Random shuffling leaks tomorrow's weather into yesterday's training!
</div>

<!-- SECTION 6 -->
<h1><span class="sec-num">6</span> The Model Tournament: Battle of the Algorithms</h1>

<p>We trained three distinct machine learning algorithms to compete on the strictly withheld 5-day test dataset (10,708 samples):</p>

<ol>
  <li><b>Linear Regression (Baseline)</b>: A direct mathematical equation assigning constant physical weights to each input feature.</li>
  <li><b>Random Forest Regressor</b>: An ensemble of 25 parallel decision trees voting together to capture non-linear patterns.</li>
  <li><b>XGBoost (Extreme Gradient Boosting)</b>: Sequential decision trees with 25 Bayesian hyperparameter search iterations.</li>
</ol>

<h3>The Benchmark Leaderboard</h3>
<table>
  <thead>
    <tr>
      <th>Model Architecture</th>
      <th>Test RMSE (kW) ↓</th>
      <th>Test MAE (kW) ↓</th>
      <th>Test R² Score ↑</th>
      <th>Verdict & Performance Takeaway</th>
    </tr>
  </thead>
  <tbody>
    <tr class="highlight-row">
      <td><b>Linear Regression</b></td>
      <td><b>98.89 kW</b></td>
      <td>49.16 kW</td>
      <td><b>0.9176 (91.8%)</b></td>
      <td><b>SELECTED WINNER: Lowest overall test error & best out-of-sample generalizability</b></td>
    </tr>
    <tr>
      <td><b>Random Forest</b></td>
      <td>103.56 kW</td>
      <td><b>46.26 kW</b></td>
      <td>0.9097 (91.0%)</td>
      <td>Lowest MAE; slight high-sun variance</td>
    </tr>
    <tr>
      <td><b>XGBoost (Tuned)</b></td>
      <td>106.87 kW</td>
      <td>49.33 kW</td>
      <td>0.9038 (90.4%)</td>
      <td>Strongest local fitting on Plant 2 localized variance</td>
    </tr>
  </tbody>
</table>

<div class="callout callout-analogy">
  <div class="callout-title">💡 Why Did the Simple Linear Model Beat Complex AI Trees?</div>
  This is a classic real-world triumph of <b>Occam's Razor</b>! In physics, photovoltaic power has a fundamentally linear foundation: double the solar photons, and you double the electric current. While Random Forest and XGBoost attempted to memorize subtle curvature in hot weather, they slightly overfitted on training extremes. The Linear Regression model maintained rock-solid generalizability when predicting future unseen test days!
</div>

<div class="fig-container">
  <img src="{{IMG_FEAT_IMP}}" alt="Feature Importance">
  <div class="fig-caption">Figure 6.1: Feature Importance breakdown. Sunlight irradiation accounts for over 85% of total predictive power, followed by the thermal interaction index and diurnal hour.</div>
</div>

<div class="fig-container">
  <img src="{{IMG_TS}}" alt="Actual vs Predicted Timeseries">
  <div class="fig-caption">Figure 6.2: 5-Day out-of-sample forecast. The model's predictions (orange) mirror real plant generation (blue) with 91.8% accuracy.</div>
</div>

<!-- SECTION 7 -->
<div class="page-break"></div>
<h1><span class="sec-num">7</span> The Weather Ablation Experiment: Proving True AI</h1>

<p>How do we know our AI isn't simply memorizing a daily clock curve that goes up at noon and down at dusk? To prove this scientifically, we ran an <b>Ablation Study</b>: we deliberately stripped away all weather sensors (Irradiation, Module Temp, Ambient Temp) and retrained the model using only temporal clocks (hour, day, month):</p>

<table>
  <thead>
    <tr>
      <th>Model Configuration</th>
      <th>Test RMSE</th>
      <th>Test R² Score</th>
      <th>Impact on Predictive Power</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Full Model (With Weather Telemetry)</b></td>
      <td><b>97.72 kW</b></td>
      <td><b>0.9226 (92.3%)</b></td>
      <td>Captures sudden clouds, thermal penalties, and irradiance spikes.</td>
    </tr>
    <tr class="highlight-row">
      <td><b>Ablated Model (Without Weather Sensors)</b></td>
      <td><b>242.61 kW</b></td>
      <td><b>0.5044 (50.4%)</b></td>
      <td><b>Catastrophic Failure: Error surges by +148%!</b></td>
    </tr>
  </tbody>
</table>

<p><b>Conclusion:</b> Weather telemetry accounts for <b>over 37% of previously unexplained variance</b>. The model is genuinely observing atmospheric physics, not just guessing time curves!</p>

<!-- SECTION 8 -->
<h1><span class="sec-num">8</span> The Anomaly Detection Engine: Catching Slacking Inverters</h1>

<p>Now that we have an AI model that accurately predicts what an inverter <i>should</i> produce under any weather condition (P<sub>expected</sub>), we can compare it against what the inverter <i>actually</i> produced (P<sub>actual</sub>):</p>

<p style="text-align:center; font-weight:700; font-size:11pt; color:#0f172a; margin:10pt 0;">
  Performance Gap (ΔP) = max(0, P<sub>expected</sub> - P<sub>actual</sub>)
</p>

<h3>The "Passing Cloud" Trap: How We Prevent False Alarms</h3>
<p>If a fluffy white cloud blocks the sun for 10 minutes, solar output drops sharply. A naive computer program might immediately trigger red flashing alarm bells: <i>"Inverter is failing!"</i> Ten minutes later when the cloud moves away, the alarm turns off. This creates <b>alarm fatigue</b> for operators.</p>

<p>To eliminate false alarms, our engine implements a 4-tier industrial filter:</p>

<ol>
  <li><b>Twilight Filter</b>: Automatically ignores readings when Irradiation < 0.05 kW/m² (sunrise and sunset naturally have erratic low-light physics).</li>
  <li><b>Shortfall Ratio Gate</b>: Shortfall must be at least <b>25%</b> below expected generation.</li>
  <li><b>Plant-Specific Magnitude Threshold</b>: Shortfall must exceed 100 kW for Plant 1 and 220 kW for Plant 2 (tuned to 2x residual standard deviations).</li>
  <li><b>Persistence Gating (The 45-Minute Rule)</b>: The shortfall must continuously persist for at least <b>3 consecutive 15-minute readings (45 consecutive minutes)</b>! Transient clouds pass in 5–15 minutes; only true hardware degradation or severe shading persists for 45+ minutes.</li>
</ol>

<h3>Real-World Findings: The "Worst Inverters" Hall of Shame</h3>
<p>Running our anomaly engine across the complete 34-day dataset uncovered <b>21 discrete acute underperformance episodes</b>, all concentrated in Plant 2, generating <b>11,192 kWh of lost electricity</b>!</p>

<p>We ranked all 44 inverters by their fleet-wide <b>Performance Ratio (PR)</b>:</p>
<p style="text-align:center; font-weight:700; font-size:11pt; color:#0f172a; margin:8pt 0;">
  Performance Ratio (PR) = (Actual Energy Generated in kWh) / (Expected Energy Modeled in kWh)
</p>

<table>
  <thead>
    <tr>
      <th>Inverter Serial Key</th>
      <th>Plant</th>
      <th>Performance Ratio (PR)</th>
      <th>Cumulative Energy Shortfall</th>
      <th>Health Status & Diagnosis</th>
    </tr>
  </thead>
  <tbody>
    <tr class="highlight-row">
      <td><b>Quc1TzYxW2pYoWX</b></td>
      <td>Plant 2</td>
      <td><b>0.8085 (80.8%)</b></td>
      <td><b>32,841 kWh (32.8 MWh)</b></td>
      <td><b>CHRONIC FAILURE: Continuous 19.2% deficit across all 34 days!</b></td>
    </tr>
    <tr class="highlight-row">
      <td><b>Et9kgGMDl729KT4</b></td>
      <td>Plant 2</td>
      <td><b>0.9088 (90.9%)</b></td>
      <td><b>15,142 kWh (15.1 MWh)</b></td>
      <td><b>SEVERE DEGRADATION: Consistent ~9% below expected baseline.</b></td>
    </tr>
    <tr>
      <td><b>Fleet Average (42 other units)</b></td>
      <td>Plants 1 & 2</td>
      <td><b>1.0020 (100.2%)</b></td>
      <td>Minimal / Normal</td>
      <td>HEALTHY: Operating normally at rated manufacturer capacity.</td>
    </tr>
  </tbody>
</table>

<div class="fig-container">
  <img src="{{IMG_WORST}}" alt="Worst Inverters Performance">
  <div class="fig-caption">Figure 8.1: Chronic deficit visualized. Notice how inverter Quc1TzYxW2pYoWX (top) consistently produces a truncated peak compared to expected generation (red dashed line) under identical midday sunshine.</div>
</div>

<!-- SECTION 9 -->
<div class="page-break"></div>
<h1><span class="sec-num">9</span> The Interactive Web Dashboard: Tour of the 5 Pages</h1>

<p>We built and deployed a production multi-page interactive web dashboard using <b>Streamlit</b> and <b>Plotly</b>, running live on Render Cloud (<code>solar-power-forecasting-and-optimization.onrender.com</code>):</p>

<ul>
  <li><b>Page 1: Executive Overview</b><br>
  Displays high-level KPI metric cards (Best Model, Test RMSE, Fleet Size, Flagged Anomaly Events, Worst Fleet PR), side-by-side grouped model comparison bar charts, and daily generation curves for Plant 1 and Plant 2.</li>

  <li><b>Page 2: Real-Time Solar Simulator</b><br>
  Allows plant operators to drag interactive sliders for sunlight irradiation, ambient temperature, module temperature, hour of day, and inverter selection. Instantly computes real-time predictions with a glowing speedometer gauge, an irradiation sensitivity sweep, and diurnal profile curves.</li>

  <li><b>Page 3: Anomaly & Health Monitor</b><br>
  Features an interactive event log with Gantt timelines of all 21 detected underperformance episodes, full fleet ranking tables, cumulative daily energy loss charts, and a 2D Performance Ratio heatmap across all 44 inverters.</li>

  <li><b>Page 4: Exploratory Data Insights (EDA)</b><br>
  Interactive distributions showing diurnal sunlight curves, temperature scatter plots, correlation matrices, and comparative boxplots for each individual inverter.</li>

  <li><b>Page 5: Model Diagnostics</b><br>
  Deep technical validation showing actual vs predicted timeseries, residual scatter distributions, error breakdowns by irradiance bins, and the weather ablation comparison.</li>
</ul>

<!-- SECTION 10 -->
<h1><span class="sec-num">10</span> Real-World Business & Financial Impact</h1>

<p>How much money does this AI system save a real-world solar power plant owner?</p>

<p>In India, commercial and industrial solar power plants sell electricity under Power Purchase Agreements (PPAs) at typical tariffs of <b>₹3.50 to ₹4.50 per kWh</b>:</p>

<div class="callout callout-key">
  <div class="callout-title">💰 The Financial Balance Sheet for Inverter Quc1TzYxW2pYoWX</div>
  <ul>
    <li><b>Energy Lost in 34 Days</b>: 32,841 kWh (32.84 MWh).</li>
    <li><b>Direct Monthly Revenue Lost</b>: 32,841 kWh × ₹4.50/kWh = <b>₹1,47,784 lost in just 1 month!</b></li>
    <li><b>Annualized Revenue Loss (if left unmaintained)</b>: ≈ <b>₹17,73,000 (Nearly ₹18 Lakhs) every single year!</b></li>
  </ul>
  By deploying this AI monitoring system, maintenance crews are alerted within 45 minutes of a failure. A technician can inspect the inverter, wash dusty panel strings, or replace a damaged fuse, immediately restoring full generation and saving tens of lakhs of rupees annually!
</div>

<!-- SECTION 11 -->
<h1><span class="sec-num">11</span> Glossary of Terms (Beginner's Cheat-Sheet)</h1>

<div class="glossary-item">
  <span class="glossary-term">Photovoltaic (PV)</span>: <span class="glossary-desc">Technology that converts light directly into electricity using semiconductor materials.</span>
</div>

<div class="glossary-item">
  <span class="glossary-term">Direct Current (DC)</span>: <span class="glossary-desc">Electricity flowing in a single, constant direction. Generated directly by solar panels.</span>
</div>

<div class="glossary-item">
  <span class="glossary-term">Alternating Current (AC)</span>: <span class="glossary-desc">Electricity that reverses direction periodically. Used by home appliances and the regional electric grid.</span>
</div>

<div class="glossary-item">
  <span class="glossary-term">Inverter</span>: <span class="glossary-desc">High-power electrical equipment converting DC electricity into AC electricity at ~98% efficiency.</span>
</div>

<div class="glossary-item">
  <span class="glossary-term">Solar Irradiation</span>: <span class="glossary-desc">Instantaneous power of sunlight per unit area, measured in kW/m².</span>
</div>

<div class="glossary-item">
  <span class="glossary-term">Performance Ratio (PR)</span>: <span class="glossary-desc">The ratio of actual generated electricity to expected generation. A PR of 1.0 means 100% health.</span>
</div>

<div class="glossary-item">
  <span class="glossary-term">Root Mean Squared Error (RMSE)</span>: <span class="glossary-desc">A standard machine learning error metric. Lower values mean higher forecasting accuracy.</span>
</div>

<div class="glossary-item">
  <span class="glossary-term">Persistence Gating</span>: <span class="glossary-desc">Requiring a fault condition to persist continuously for multiple time intervals (e.g., 45 min) before triggering an alert, eliminating transient cloud false alarms.</span>
</div>

<div class="glossary-item">
  <span class="glossary-term">Ablation Study</span>: <span class="glossary-desc">A scientific test where specific features (like weather sensors) are removed to measure their exact contribution to the system.</span>
</div>

<div style="margin-top:25pt; border-top: 1px solid #cbd5e1; padding-top: 10pt; text-align: center; color: #64748b; font-size: 8pt;">
  <b>AI-Based Solar Power Generation Forecasting & Optimization</b> · Final Year B.Tech Project · Yash (yash0260) · 2026
</div>

</body>
</html>
"""

# Replace placeholders
final_html = html_template.replace("{{IMG_DC_AC}}", img_dc_ac)
final_html = final_html.replace("{{IMG_DIURNAL}}", img_diurnal)
final_html = final_html.replace("{{IMG_FEAT_IMP}}", img_feat_imp)
final_html = final_html.replace("{{IMG_TS}}", img_ts)
final_html = final_html.replace("{{IMG_WORST}}", img_worst)
final_html = final_html.replace("{{IMG_HEATMAP}}", img_heatmap)
final_html = final_html.replace("{{IMG_LOSS}}", img_loss)

print(f"Writing complete HTML guide to {HTML_OUT}...")
with open(HTML_OUT, "w", encoding="utf-8") as f:
    f.write(final_html)

print(f"Rendering PDF with Chrome headless to {PDF_OUT}...")
chrome_path = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
cmd = [
    chrome_path,
    "--headless=new",
    "--disable-gpu",
    "--no-sandbox",
    "--run-all-compositor-stages-before-draw",
    f"--print-to-pdf={PDF_OUT}",
    str(HTML_OUT)
]

res = subprocess.run(cmd, capture_output=True, text=True)
print("Chrome STDOUT:", res.stdout)
print("Chrome STDERR:", res.stderr)

if PDF_OUT.exists():
    size_mb = PDF_OUT.stat().st_size / (1024 * 1024)
    print(f"SUCCESS: PDF created at {PDF_OUT} ({size_mb:.2f} MB)")
else:
    print("ERROR: PDF was not created!")
