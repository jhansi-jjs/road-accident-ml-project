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
| `Number_of_Vehicles` | Collision Geometry | **At-crash** | Minimal | Number of vehicles involved in the collision. Represents collision complexity (multi-vehicle pileup vs single-vehicle obstacle collision). Available at dispatch. |
| `Did_Police_Officer_Attend_Scene_of_Accident` | Operational Response | **Post-crash** | **Moderate Leakage** | Police attendance is legally mandated for fatal/severe injury collisions in the UK, whereas slight property-only or minor bump incidents may be reported without attendance. Flagged as operational artifact. |
| `Number_of_Casualties` | Medical Outcome | **Post-crash** | **High Entanglement** | The number of casualties is directly correlated with severity definitions (e.g. fatal accident = $\ge 1$ death). Evaluated with caution; model tested with and without post-crash entanglement to guarantee pre-dispatch deployability. |

---

## Dual Feature Set Protocol for Research Rigor
To demonstrate complete academic transparency, our framework defines two feature evaluation configurations:
1. **Full Operational Set (Benchmark)**: Includes all recorded tabular indicators (matches standard published benchmarks for direct comparison).
2. **Pre-Dispatch / Pure Predictive Set (Strict No-Leakage)**: Excludes post-event operational features (`Did_Police_Officer_Attend_Scene_of_Accident`, `Number_of_Casualties`), using only environmental, structural, temporal, and initial collision attributes available *before or at the precise moment of emergency dispatch*.
