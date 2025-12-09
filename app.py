import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from google import genai
from google.genai import types
import json
import os
from kinematics_solver import get_rotation_matrix, calculate_strut_lengths, get_bone_transform

# --- PAGE CONFIGURATION ---
st.set_page_config(layout="wide", page_title="Hexapod Planner AI", page_icon="🦴")

# --- STATE MANAGEMENT (SESSION STATE) ---
# Initialize variables so they can be modified by the AI
defaults = {
    'rx_total': 10.0, 'ry_total': 5.0, 'rz_total': 0.0,
    'tx_total': 0.0, 'ty_total': 0.0, 'tz_total': 20.0,
    'cor_x': 0.0, 'cor_y': 0.0, 'cor_z': 350.0,
    'dias_totales': 30 # days_total
}

for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

# --- AI FUNCTION (GEMINI) ---
def analyze_xray_gemini(uploaded_file, api_key):
    """
    Sends the image to Gemini 2.0 Flash/Pro for geometric parameter extraction.
    """
    try:
        client = genai.Client(api_key=api_key)
        
        # Read image bytes
        image_bytes = uploaded_file.getvalue()
        
        prompt = """
        Act as an expert orthopedic surgeon specializing in external fixation. 
        Analyze this AP and Lateral radiograph (assuming they are in the image).
        Estimate the deformity parameters required for correction with a hexapod fixator.
        
        IMPORTANT: Your response must be EXCLUSIVELY a valid JSON object.
        Do not include markdown code blocks (```json). Only the raw JSON text.
        
        Required fields (estimated):
        - rx_total: Rotation about the X-axis (Pitch) in degrees.
        - ry_total: Rotation about the Y-axis (Roll) in degrees.
        - rz_total: Rotation about the Z-axis (Yaw) in degrees (usually 0 if no clear axial rotation is visible).
        - tx_total: Translation along X in mm.
        - ty_total: Translation along Y in mm.
        - tz_total: Lengthening/Shortening along Z in mm.
        
        If you cannot determine a value with certainty, use 0.0.
        """

        # Create content for the API
        response = client.models.generate_content(
            model="gemini-2.0-flash", # Use Flash for speed/vision, or Pro if available
            contents=[
                types.Content(
                    parts=[
                        types.Part.from_bytes(data=image_bytes, mime_type=uploaded_file.type),
                        types.Part.from_text(text=prompt)
                    ]
                )
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            )
        )
        
        return json.loads(response.text)

    except Exception as e:
        st.error(f"AI Analysis Error: {e}")
        return None

def update_params_from_ai():
    """Callback to update sliders from the AI JSON result"""
    if 'ai_results' in st.session_state and st.session_state['ai_results']:
        res = st.session_state['ai_results']
        st.session_state.rx_total = float(res.get('rx_total', 0))
        st.session_state.ry_total = float(res.get('ry_total', 0))
        st.session_state.rz_total = float(res.get('rz_total', 0))
        st.session_state.tx_total = float(res.get('tx_total', 0))
        st.session_state.ty_total = float(res.get('ty_total', 0))
        st.session_state.tz_total = float(res.get('tz_total', 0))
        st.success("✅ Parameters transferred to the planning simulation.")

# --- SIDEBAR: CONTROLS ---
with st.sidebar:
    st.header("⚙️ Fixator Configuration")
    
    # API Key Input (Security)
    api_key = st.text_input("Gemini API Key", type="password", help="Required for AI diagnosis")
    
    st.subheader("Frame Geometry")
    radio_base = st.slider("Base Ring Radius (mm)", 100, 300, 180)
    radio_plataforma = st.slider("Mobile Ring Radius (mm)", 100, 300, 150)
    altura_inicial = st.slider("Initial Height (mm)", 100, 400, 200)

    st.subheader("Planning")
    # Sliders are linked to session_state via the 'key' argument
    dias = st.number_input("Correction Days", 1, 365, key='dias_totales')
    
    st.subheader("Deformity (COR & Translation)")
    st.number_input("COR X", -100.0, 100.0, step=5.0, key='cor_x')
    st.number_input("COR Y", -100.0, 100.0, step=5.0, key='cor_y')
    st.number_input("COR Z", -100.0, 500.0, step=5.0, key='cor_z')
    
    st.markdown("---")
    st.markdown("**Target Correction:**")
    st.number_input("Tx (mm)", -50.0, 50.0, step=1.0, key='tx_total')
    st.number_input("Ty (mm)", -50.0, 50.0, step=1.0, key='ty_total')
    st.number_input("Tz (Lengthening)", -50.0, 100.0, step=1.0, key='tz_total')
    st.slider("Rx (Pitch)", -45.0, 45.0, key='rx_total')
    st.slider("Ry (Roll)", -45.0, 45.0, key='ry_total')
    st.slider("Rz (Yaw)", -45.0, 45.0, key='rz_total')

# --- MAIN LOGIC ---

st.title("🦿 Hexapod Fixator Planner Pro")
st.markdown("AI-assisted planning system for bone deformity correction.")

# TABS
tab_ai, tab_plan, tab_data = st.tabs(["🤖 AI Diagnosis (Beta)", "📈 3D Simulation & Plan", "📋 Data Table"])

# --- TAB 1: AI DIAGNOSIS ---
with tab_ai:
    st.info("Upload an X-ray (AP/Lat) for Gemini Vision to estimate correction parameters.")
    uploaded_file = st.file_uploader("Upload Radiograph", type=["jpg", "png", "jpeg", "dcm"])
    
    if uploaded_file and api_key:
        col_img, col_res = st.columns([1, 1])
        with col_img:
            st.image(uploaded_file, caption="Patient Radiograph", use_container_width=True)
            if st.button("🔍 Analyze with Gemini"):
                with st.spinner("Gemini analyzing bone geometry..."):
                    result = analyze_xray_gemini(uploaded_file, api_key)
                    if result:
                        st.session_state['ai_results'] = result
        
        with col_res:
            if 'ai_results' in st.session_state:
                st.subheader("Estimated Results")
                st.json(st.session_state['ai_results'])
                st.button("⬇️ Transfer Values to Simulator", on_click=update_params_from_ai)
    elif uploaded_file and not api_key:
        st.warning("Please enter your API Key in the sidebar.")

# --- GEOMETRIC CALCULATIONS ---
# Static definitions
COR = np.array([st.session_state.cor_x, st.session_state.cor_y, st.session_state.cor_z])
base_angles = np.radians([0, 60, 120, 180, 240, 300]) 
platform_angles = np.radians([30, 90, 150, 210, 270, 330]) 

# Ring Coordinates
base_x = radio_base * np.cos(base_angles)
base_y = radio_base * np.sin(base_angles)
base_points = np.vstack((base_x, base_y, np.zeros(6))).T

movil_x = radio_plataforma * np.cos(platform_angles)
movil_y = radio_plataforma * np.sin(platform_angles)
p_local_centered = np.vstack((movil_x, movil_y, np.zeros(6))).T

# Define "Bones" for visualization (Simplified)
# Proximal Bone: Fixed to the base (z=0) extending towards z=-100
bone_prox_start = np.array([0, 0, -50])
bone_prox_end = np.array([0, 0, 50]) # Extends slightly above the base ring

# Distal Bone: Moves with the mobile ring. 
# Initially (no correction) is aligned with the mobile ring.
bone_dist_start = np.array([0, 0, altura_inicial - 50])
bone_dist_end = np.array([0, 0, altura_inicial + 150])

# --- FRAME GENERATION FOR ANIMATION ---
frames = []
steps = st.session_state.dias_totales
plan_data = []

# Calculate daily steps
deltas = {
    'rx': st.session_state.rx_total / steps, 'ry': st.session_state.ry_total / steps, 'rz': st.session_state.rz_total / steps,
    'tx': st.session_state.tx_total / steps, 'ty': st.session_state.ty_total / steps, 'tz': st.session_state.tz_total / steps
}

# Initialize Day 0
l_prev, p_movil_0 = calculate_strut_lengths(0,0,0,0,0,0, COR, base_points, p_local_centered, altura_inicial)

for day in range(steps + 1):
    # Accumulated values
    vals = {k: v * day for k, v in deltas.items()}
    
    # Calculate Kinematics
    lengths, p_movil_curr = calculate_strut_lengths(
        vals['rx'], vals['ry'], vals['rz'], vals['tx'], vals['ty'], vals['tz'],
        COR, base_points, p_local_centered, altura_inicial
    )
    
    # Transform Distal Bone
    b_dist_s_new, b_dist_e_new = get_bone_transform(
        vals['rx'], vals['ry'], vals['rz'], vals['tx'], vals['ty'], vals['tz'],
        COR, bone_dist_start, bone_dist_end
    )
    
    # Save data for table
    if day > 0:
        row = [day] + [round(l, 2) for l in lengths] + [round(l - l_prev[i], 2) for i, l in enumerate(lengths)]
        plan_data.append(row)
        l_prev = lengths # Update for next differential

    # CREATE TRACES FOR THE FRAME
    traces = []
    
    # 1. Mobile Ring
    traces.append(go.Scatter3d(
        x=np.append(p_movil_curr[:,0], p_movil_curr[0,0]),
        y=np.append(p_movil_curr[:,1], p_movil_curr[0,1]),
        z=np.append(p_movil_curr[:,2], p_movil_curr[0,2]),
        mode='lines+markers', line=dict(color='orange', width=4), marker=dict(size=4)
    ))
    
    # 2. Struts (6 lines)
    x_struts, y_struts, z_struts = [], [], []
    for i in range(6):
        x_struts.extend([base_points[i,0], p_movil_curr[i,0], None])
        y_struts.extend([base_points[i,1], p_movil_curr[i,1], None])
        z_struts.extend([base_points[i,2], p_movil_curr[i,2], None])
    
    traces.append(go.Scatter3d(
        x=x_struts, y=y_struts, z=z_struts,
        mode='lines', line=dict(color='grey', width=3), hoverinfo='none'
    ))
    
    # 3. Distal Bone (Mobile)
    traces.append(go.Scatter3d(
        x=[b_dist_s_new[0], b_dist_e_new[0]],
        y=[b_dist_s_new[1], b_dist_e_new[1]],
        z=[b_dist_s_new[2], b_dist_e_new[2]],
        mode='lines', line=dict(color='#ff9999', width=12), name='Distal Bone'
    ))

    # Add frame
    frames.append(go.Frame(data=traces, name=str(day)))

# --- TAB 2: VISUALIZATION ---
with tab_plan:
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # BUILD INITIAL FIGURE (DAY 0)
        fig = go.Figure(
            data=[
                # Base Ring (Static)
                go.Scatter3d(
                    x=np.append(base_points[:,0], base_points[0,0]),
                    y=np.append(base_points[:,1], base_points[0,1]),
                    z=np.append(base_points[:,2], base_points[0,2]),
                    mode='lines+markers', line=dict(color='blue', width=4), name="Base Ring"
                ),
                # Mobile Ring (Initial - Placeholder for animation)
                go.Scatter3d(
                    x=np.append(p_movil_0[:,0], p_movil_0[0,0]),
                    y=np.append(p_movil_0[:,1], p_movil_0[0,1]),
                    z=np.append(p_movil_0[:,2], p_movil_0[0,2]),
                    mode='lines+markers', line=dict(color='orange', width=4), name="Mobile Ring"
                ),
                # Struts (Initial)
                go.Scatter3d(
                    x=[], y=[], z=[], # Filled with frames
                    mode='lines', line=dict(color='grey', width=3), showlegend=False
                ),
                # Proximal Bone (Static)
                go.Scatter3d(
                    x=[bone_prox_start[0], bone_prox_end[0]],
                    y=[bone_prox_start[1], bone_prox_end[1]],
                    z=[bone_prox_start[2], bone_prox_end[2]],
                    mode='lines', line=dict(color='white', width=12), name='Proximal Bone'
                ),
                # Distal Bone (Initial)
                go.Scatter3d(
                    x=[bone_dist_start[0], bone_dist_end[0]],
                    y=[bone_dist_start[1], bone_dist_end[1]],
                    z=[bone_dist_start[2], bone_dist_end[2]],
                    mode='lines', line=dict(color='#ff9999', width=12), name='Distal Bone'
                ),
                # COR
                go.Scatter3d(
                    x=[st.session_state.cor_x], y=[st.session_state.cor_y], z=[st.session_state.cor_z],
                    mode='markers', marker=dict(color='red', size=5, symbol='diamond'), name='COR'
                )
            ],
            frames=frames
        )

        # ANIMATION CONTROLS
        fig.update_layout(
            title="4D Kinematic Simulation",
            scene=dict(
                xaxis=dict(range=[-300, 300], backgroundcolor="black"),
                yaxis=dict(range=[-300, 300], backgroundcolor="black"),
                zaxis=dict(range=[-50, 500], backgroundcolor="black"),
                aspectmode='manual', aspectratio=dict(x=1, y=1, z=1.2)
            ),
            updatemenus=[{
                "buttons": [
                    {
                        "args": [None, {"frame": {"duration": 100, "redraw": True}, "fromcurrent": True}],
                        "label": "▶ Play",
                        "method": "animate"
                    },
                    {
                        "args": [[None], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate", "transition": {"duration": 0}}],
                        "label": "⏸ Pause",
                        "method": "animate"
                    }
                ],
                "direction": "left",
                "pad": {"r": 10, "t": 87},
                "showactive": False,
                "type": "buttons",
                "x": 0.1, "xanchor": "right", "y": 0, "yanchor": "top"
            }],
            sliders=[{
                "active": 0,
                "yanchor": "top", "xanchor": "left",
                "currentvalue": {"font": {"size": 20}, "prefix": "Day: ", "visible": True, "xanchor": "right"},
                "transition": {"duration": 300, "easing": "cubic-in-out"},
                "pad": {"b": 10, "t": 50},
                "len": 0.9, "x": 0.1, "y": 0,
                "steps": [{"args": [[f"{k}"], {"frame": {"duration": 300, "redraw": True}, "mode": "immediate", "transition": {"duration": 300}}], "label": str(k), "method": "animate"} for k in range(steps + 1)]
            }]
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.write("### Final State")
        st.metric("Total Lengthening", f"{st.session_state.tz_total} mm")
        
        # Clinical Alert
        distraction_rate = st.session_state.tz_total / st.session_state.dias_totales
        st.metric("Distraction Rate", f"{distraction_rate:.2f} mm/day")
        if distraction_rate > 1.0:
            st.error("⚠️ CLINICAL ALERT! Rate > 1mm/day. Risk of neural injury or pseudoarthrosis.")
        elif distraction_rate < 0.25:
            st.warning("⚠️ Low rate. Risk of premature consolidation.")
        else:
            st.success("✅ Optimal physiological rate.")

# --- TAB 3: DATA ---
with tab_data:
    st.header("Daily Adjustment Protocol")
    columns = ["Day"] + [f"L{i+1} (mm)" for i in range(6)] + [f"Δ{i+1}" for i in range(6)]
    df_plan = pd.DataFrame(plan_data, columns=columns)
    
    st.dataframe(df_plan.style.format("{:.2f}").background_gradient(cmap="Blues", subset=[f"Δ{i+1}" for i in range(6)]), use_container_width=True)
    
    csv = df_plan.to_csv(index=False).encode('utf-8')
    st.download_button("📥 Download Plan CSV", csv, "hexapod_plan.csv", "text/csv")