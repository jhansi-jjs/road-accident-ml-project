# Feature Justification & Label-Leakage Audit

## Overview
A critical flaw in standard road accident severity literature is **label leakage**: including features that are consequences or operational reactions to accident severity rather than pre-crash or at-crash predictors. This document audits every feature in the UK DfT Road Accident dataset used in this project to establish clean methodological validity.

---

## Feature Audit & Temporal Availability Classification

| Feature Name | Category | Temporal Availability | Potential Leakage Risk | Methodological Handling / Rationale |
| :--- | :--- | :--- | :--- | :--- |
| `Police_Force` | Spatial/Jurisdiction | **Pre-crash** | None | Encodes geographic jurisdiction, policing protocols, and regional road administration. |
| `Day_of_Week` | Temporal | **Pre-crash** | None | Captures traffic volume and driver behavioral patterns (weekday commute vs weekend leisure). |
| `Year` | Temporal Trend | **Pre-crash** | None | Captures macroeconomic safety improvements, vehicle safety fleet turnover over time. |
| `1st_Road_Class`, `2nd_Road_Class` | Infrastructure | **Pre-crash** | None | Official road classification (Motorway, Class A, B, unclassified). Known physical environment. |
| `Speed_limit` | Regulatory | **Pre-crash** | None | Statutory speed limit of the road segment. High causal driver of kinetic impact energy ($E_k = \frac{1}{2}mv^2$). |
| `Road_Type` | Infrastructure | **Pre-crash** | None | Single carriageway, dual carriageway, roundabout, slip road, one-way. |
| `Urban_or_Rural_Area` | Spatial Setting | **Pre-crash** | None | Rural roads have higher impact speeds and longer EMS emergency response times compared to urban roads. |
| `Weather_Conditions` | Environmental | **Pre-crash** | None | Rain, fog, snow, crosswinds affecting visibility and traction. |
| `Road_Surface_Conditions` | Surface State | **Pre-crash** | None | Wet/damp, ice, snow, surface flooding altering braking distance. |
| `Light_Conditions` | Ambient Visibility | **Pre-crash** | None | Daylight, street lights lit, street lights unlit, darkness. Critical perceptual factor. |
| `Junction_Control` | Traffic Engineering | **Pre-crash** | None | Signalized, give-way, stop sign, uncontrolled. |
| `Pedestrian_Crossing-Human_Control` | Safety Infrastructure | **Pre-crash** | None | School patrol, police control, none. |
| `Pedestrian_Crossing-Physical_Facilities` | Safety Infrastructure | **Pre-crash** | None | Zebra crossing, pedestrian phase signal, footbridge, none. |
| `Number_of_Vehicles` | Collision Geometry | **At-crash (Dispatch Call)** | Minimal | Number of vehicles involved in the collision. Typically observable at the initial emergency report ("multi-vehicle vs single-vehicle collision"), though subject to scene update. |
| `Did_Police_Officer_Attend_Scene_of_Accident` | Operational Response | **Post-crash (Excluded)** | **Moderate Leakage** | Police attendance is legally mandated for fatal/severe injury collisions in the UK. **Excluded by default (`strict_dispatch_only=True`)** from training, evaluation, and deployment. |
| `Number_of_Casualties` | Medical Outcome | **Post-crash (Excluded)** | **High Entanglement** | Casualty count is a direct downstream outcome of severity definitions (e.g., fatal crash = $\ge 1$ death) and is unknown prior to EMS triage. **Excluded by default (`strict_dispatch_only=True`)** from training, evaluation, and deployment. |

---

## Strict Prediction-Time Feature Policy
To eliminate outcome leakage:
1. **Default Pipeline (`strict_dispatch_only=True`)**: Excludes post-event variables (`Did_Police_Officer_Attend_Scene_of_Accident`, `Number_of_Casualties`) from cross-validation, ablation experiments, final training, and the live Flask inference form/API, retaining only pre-crash structural/environmental variables and initial collision vehicle count (`43` one-hot/numeric features).
2. **Audit Traceability**: Legacy pre-audit baselines retained all `45` columns (`strict_dispatch_only=False`), which is disabled by default and never deployed.
