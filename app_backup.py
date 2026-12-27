import streamlit as st
import sympy as sp
import math
import plotly.graph_objects as go
import numpy as np
def calculate_condition_number(A):
    A_numeric = np.array(A, dtype=float)

    return np.linalg.cond(A_numeric)
st.set_page_config(
    page_title="LinSolve",
    layout="wide"

)
st.title("LinSolve")
st.subheader("Parametrik Lineer Sistem Analizcisi")
st.write(
    "Parametreye bağlı lineer sistemleri incele "
    "ve çözüm yapılarını analiz et"
)
st.divider()
tab1, tab2 = st.tabs([
    "Genel Sistem Analizi",
    "Fiziksel Uygulamalar"
])
with tab1:
    st.sidebar.header("Sistem ayarlari")
    rows = st.selectbox(
        "Denklem sayısını seç",
        [2, 3, 4]
    )
    cols = st.selectbox(
        "Değisken sayısını seç",
        [2, 3, 4]
    )
    st.subheader("Katsayılar matrisi")
    matrix_values = []
    for i in range(rows):
        row_values = []
        columns = st.columns(cols)
        for j in range(cols):
            with columns[j]:
                value = st.text_input(
                    f"a{i+1}{j+1}",
                    key=f"a_{i}_{j}"
                )
            row_values.append(value)
        matrix_values.append(row_values)
    if all(value.strip() for row in matrix_values for value in row):
        try:
            user_matrix = sp.Matrix([
                [sp.Rational(value) for value in row]
                for row in matrix_values
            ])
            st.subheader("Oluşturulan Matris")
            st.write(user_matrix)
        except (ValueError, TypeError):
            st.error("Geçerli sayısal değerler girin")
    else:
        st.info("Bütün matris elemanlarını doldurun")
    st.write(matrix_values)
    st.subheader("Sağ Taraf")
    right_values = []
    for i in range(rows):
        value = st.text_input(
            f"b{i+1}",
            key=f"b_{i}"
        )
        right_values.append(value)
    if all(value.strip() for value in right_values):
        try:
            user_vector = sp.Matrix([
                [sp.Rational(right_values[i])]
                for i in range(rows)
            ])
            st.subheader("Oluşturulan Sağ Taraf Matrisi")
            st.write(user_vector)
        except (ValueError, TypeError, ZeroDivisionError):
            st.error("Geçerli sayısal değerler girin")
    else:
        st.info("Bütün sağ taraf elemanlarını doldurun")
    st.write(right_values)
    homogeneous = st.sidebar.toggle(
        "Homojen Sistem",
        value=False
    )

    if 'user_matrix' in locals() and (homogeneous or 'user_vector' in locals()):

        A = user_matrix

        if homogeneous:
            b = sp.zeros(rows, 1)
        else:
            b = user_vector

        rank_A = A.rank()
        rank_aug = A.row_join(b).rank()

        if A.rows == A.cols:
            det = sp.factor(A.det())
        else:
            det = None

        st.header("Sistem Analizi")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("Katsayılar Matrisi")
            st.latex(sp.latex(A))

        with col2:
            st.markdown("Sağ Taraf")
            st.latex(sp.latex(b))

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Determinant",
            str(det) if det is not None else "Tanimsiz"
        )
        c2.metric("Rank(A)", str(rank_A))
        c3.metric("Rank([A|b])", str(rank_aug))

        st.divider()
        st.markdown("Çözüm Analizi")

        if rank_A < rank_aug:
            st.error("Çözüm yok.")

        elif rank_A == A.cols:
            st.success("Tek çözüm")
            st.latex(sp.latex(sp.linsolve((A, b))))

        else:
            st.info("Sonsuz adet çözüm")
            st.latex(sp.latex(sp.linsolve((A, b))))

    else:
        st.info("Bütün matris elemanlarını doldurun.")
    st.divider()
    st.caption("LinSolve | Parametrik Lineer Sistem Analizcisi")
with tab2:
    st.title("Fiziksel Sistemlerin Matematiksel Analizi")

    st.subheader(
        "Farklı fiziksel sistemlerde parametre değişimleri, "
        "doğrusal denklem sistemlerinin çözüm yapısını ve "
        "çözüm hassasiyetini nasıl etkiler?"
    )

    st.write(
        """
        Bu bölümde, farklı fiziksel olaylar doğrusal denklem
        sistemleri kullanılarak modellenmektedir.

        Sistemlerdeki fiziksel parametrelerin değişiminin;
        determinant, matris rankı, çözümün varlığı ve tekliği
        ile çözüm hassasiyeti üzerindeki etkileri incelenmektedir.

        Amaç, doğrusal denklem sistemlerinin fiziksel olayları
        modellemedeki rolünü matematiksel ve görsel olarak
        ortaya koymaktır.
        """
    )

    st.divider()
    st.header("Fiziksel Uygulamalar")
    st.write(
        "Gerçek hayattaki fiziksel sistemlerin "
        "lineer denklem modelleriyle analizi."
    )
    st.subheader("İki Kablolu Yük Dengesi")

    st.write(
        "İki kablo tarafindan taşınan bir yükün "
        "denge durumunu inceleyelim."
    )

    W = st.number_input(
        "Yükün ağırlığı (N)",
        min_value=1.0,
        value=100.0
    )

    alpha = st.slider(
        "Birinci kablonun açısı",
        min_value=1,
        max_value=89,
        value=30
    )

    beta = st.slider(
        "Ikinci kablonun açısı",
        min_value=1,
        max_value=89,
        value=60
    )
    alpha_rad = sp.pi * alpha / 180
    beta_rad = sp.pi * beta / 180

    A = sp.Matrix([
        [sp.cos(alpha_rad), -sp.cos(beta_rad)],
        [sp.sin(alpha_rad), sp.sin(beta_rad)]
    ])

    b = sp.Matrix([0, W])
    det_A = sp.trigsimp(A.det())
    st.subheader("Açı Ölçüm Belirsizliği Analizi")

    if abs(float(det_A)) > 1e-10:

        A_original = np.array(A, dtype=float)
        b_original = np.array(b, dtype=float).reshape(2)

        original_solution = np.linalg.solve(
            A_original, b_original
        )

        angle_changes = [-5, -2, -1, 0, 1, 2, 5]

        tested_angles = []
        tested_T1 = []
        tested_T2 = []
        sensitivity_data = []

        for change in angle_changes:

            new_alpha = alpha + change

            if 1 <= new_alpha <= 89:

                a_rad = math.radians(new_alpha)
                b_rad = math.radians(beta)

                A_new = np.array([
                    [math.cos(a_rad), -math.cos(b_rad)],
                    [math.sin(a_rad), math.sin(b_rad)]
                ])

                new_solution = np.linalg.solve(
                    A_new, b_original
                )
                sensitivity_data.append({
                    "Açı değişimi (°)": change,
                    "T1 (N)": round(new_solution[0], 4),
                    "T2 (N)": round(new_solution[1], 4),
                    "T1 değişimi (%)": round(
                        abs((new_solution[0] - original_solution[0])
                        / original_solution[0]) * 100, 4
                    ),
                    "T2 değişimi (%)": round(
                        abs((new_solution[1] - original_solution[1])
                        / original_solution[1]) * 100, 4
                    )
                })

                tested_angles.append(new_alpha)
                tested_T1.append(new_solution[0])
                tested_T2.append(new_solution[1])

        fig_sensitivity = go.Figure()

        fig_sensitivity.add_trace(
            go.Scatter(
                x=tested_angles,
                y=tested_T1,
                mode="lines+markers",
                name="T1"
            )
        )

        fig_sensitivity.add_trace(
            go.Scatter(
                x=tested_angles,
                y=tested_T2,
                mode="lines+markers",
                name="T2"
            )
        )

        fig_sensitivity.update_layout(
            title="Açı Değişiminin Gerilme Kuvvetlerine Etkisi",
            xaxis_title="Birinci Kablonun Açısı (Derece)",
            yaxis_title="Gerilme Kuvveti (N)"
        )

        st.plotly_chart(
            fig_sensitivity,
            use_container_width=True
        )

        st.write("Başlangıç çözümü:")
        st.write({
            "T1": float(original_solution[0]),
            "T2": float(original_solution[1])
        })

    else:
        st.warning(
            "Başlangıç sistemi tekil olduğu için "
            "hassasiyet analizi yapılamıyor."
        )


    det_A = sp.trigsimp(A.det())

    st.subheader("Matematiksel Model")
    st.markdown("### Fiziksel Denge Denklemleri")

    st.latex(
        r"T_1\cos(\alpha)-T_2\cos(\beta)=0"
    )

    st.latex(
        r"T_1\sin(\alpha)+T_2\sin(\beta)=W"
    )
    st.markdown(
        """
        Cisim statik dengede olduğundan üzerine etki eden
        net kuvvet 0 olmalidir. Bu koşul, yatay ve düşey
        doğrultularda ayrı ayrı degerlendirilir.

        **1. Yatay Kuvvet Dengesi**

        Birinci ve ikinci kablonun yatay kuvvet bileşenleri
        zıt yonludur ve büyüklükleri birbirine eşit olmalidir.
        Böylece cisim sağa veya sola hareket etmez.

        **2. Dusey Kuvvet Dengesi**

        Kablolarin yukari yönlü kuvvet bileşenlerinin toplamı,
        cismin aşağı yönlü ağırlığına eşit olmalıdır.

        Bu iki koşul birlikte sağlandığında cisim statik
        dengede kalır ve yukarıdaki denklemler ortaya çıkar.
        """
    )

    st.markdown("### Bilinmeyenler")

    st.write("T_1: Birinci kablonun gerilme kuvveti (N)")
    st.write("T_2: İkinci kablonun gerilme kuvveti (N)")

    st.markdown("### Matris Formu")

    st.latex(
        r"\begin{pmatrix}"
        r"\cos\alpha & -\cos\beta \\"
        r"\sin\alpha & \sin\beta"
        r"\end{pmatrix}"
        r"\begin{pmatrix}T_1\\T_2\end{pmatrix}"
        r"="
        r"\begin{pmatrix}0\\W\end{pmatrix}"
    )

    st.write("Katsayılar matrisi:")
    st.latex(sp.latex(A))

    st.write("Sağ taraf vektörü:")
    st.latex(sp.latex(b))

    st.metric("Determinant", f"{float(det_A):.4f}")
    st.subheader("Gerilme Kuvvetleri")

    st.subheader("Çözüm Hassasiyeti")

    condition_number = np.linalg.cond(
        np.array(A).astype(float)
    )

    st.metric(
        "Koşul Sayısı",
        f"{condition_number:.4f}"
    )
    st.write(
        """
        Koşul sayısı, katsayılar matrisindeki küçük değişimlerin
        çözüm üzerindeki etkisini değerlendirmemize yardımcı olur.

        Koşul sayısının 1'e yakın olması sistemin iyi koşullu,
        çok büyük olması ise kötü koşullu olduğunu gösterir.
        """
    )

    if abs(float(det_A)) > 1e-10:

        solution = A.inv() * b

        T1 = solution[0]
        T2 = solution[1]

        st.metric("Birinci Kablo Gerilmesi (T1)", f"{float(T1):.2f} N")
        st.metric("Ikinci Kablo Gerilmesi (T2)", f"{float(T2):.2f} N")
        st.subheader("Fiziksel Sistemin Görselleştirilmesi")

        alpha_float = math.radians(alpha)
        beta_float = math.radians(beta)

        # Kabloların sabitleme noktaları
        left_anchor = (
            -2 * math.cos(alpha_float),
            2 * math.sin(alpha_float)
        )

        right_anchor = (
            2 * math.cos(beta_float),
            2 * math.sin(beta_float)
        )

        # Kuvvet vektörlerinin uzunlukları
        scale = 1.2 / W

        t1_length = float(T1) * scale
        t2_length = float(T2) * scale

        fig_force = go.Figure()

        # Birinci kablo
        fig_force.add_trace(go.Scatter(
            x=[left_anchor[0], 0],
            y=[left_anchor[1], 0],
            mode="lines",
            line=dict(color="royalblue", width=4),
            name="Birinci Kablo"
        ))

        # İkinci kablo
        fig_force.add_trace(go.Scatter(
            x=[0, right_anchor[0]],
            y=[0, right_anchor[1]],
            mode="lines",
            line=dict(color="seagreen", width=4),
            name="İkinci Kablo"
        ))

        # Sabitleme noktaları ve yük
        fig_force.add_trace(go.Scatter(
            x=[left_anchor[0], right_anchor[0], 0],
            y=[left_anchor[1], right_anchor[1], 0],
            mode="markers",
            marker=dict(size=[12, 12, 16]),
            name="Noktalar"
        ))

        # T1 kuvvet vektörü
        fig_force.add_annotation(
            x=-t1_length * math.cos(alpha_float),
            y=t1_length * math.sin(alpha_float),
            ax=0,
            ay=0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.5,
            arrowwidth=3,
            arrowcolor="royalblue"
        )

        # T2 kuvvet vektörü
        fig_force.add_annotation(
            x=t2_length * math.cos(beta_float),
            y=t2_length * math.sin(beta_float),
            ax=0,
            ay=0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.5,
            arrowwidth=3,
            arrowcolor="seagreen"
        )
        # Açı yaylarının çizimi

        arc_radius = 0.42

        # Alfa açısı: sol yatay doğrultu ile birinci kablo
        alpha_angles = np.linspace(
            math.pi - alpha_float,
            math.pi,
            50
        )

        fig_force.add_trace(go.Scatter(
            x=arc_radius * np.cos(alpha_angles),
            y=arc_radius * np.sin(alpha_angles),
            mode="lines",
            line=dict(color="black", width=2),
            showlegend=False,
            hoverinfo="skip"
        ))

        # Beta açısı: sağ yatay doğrultu ile ikinci kablo
        beta_angles = np.linspace(
            0,
            beta_float,
            50
        )

        fig_force.add_trace(go.Scatter(
            x=arc_radius * np.cos(beta_angles),
            y=arc_radius * np.sin(beta_angles),
            mode="lines",
            line=dict(color="black", width=2),
            showlegend=False,
            hoverinfo="skip"
        ))

        # Açı etiketleri
        alpha_mid = math.pi - alpha_float / 2
        beta_mid = beta_float / 2

        fig_force.add_annotation(
            x=0.58 * math.cos(alpha_mid),
            y=0.58 * math.sin(alpha_mid),
            text=f"α = {alpha}°",
            showarrow=False,
            font=dict(size=14, color="black")
        )

        fig_force.add_annotation(
            x=0.58 * math.cos(beta_mid),
            y=0.58 * math.sin(beta_mid),
            text=f"β = {beta}°",
            showarrow=False,
            font=dict(size=14, color="black")
        )

        # Kuvvetlerin yatay ve düşey bileşenleri

        t1x = -t1_length * math.cos(alpha_float)
        t1y = t1_length * math.sin(alpha_float)

        t2x = t2_length * math.cos(beta_float)
        t2y = t2_length * math.sin(beta_float)

        # Yatay ve düşey kuvvet bileşenleri

        components = [
            (0, 0, t1x, 0, "T1x"),
            (t1x, 0, t1x, t1y, "T1y"),
            (0, 0, t2x, 0, "T2x"),
            (t2x, 0, t2x, t2y, "T2y")
        ]

        for x0, y0, x1, y1, label in components:
            fig_force.add_trace(go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(
                    color="#dedede",
                    width=2,
                    dash="dash"
                ),
                showlegend=False,
                hoverinfo="skip"
            ))

        # Bileşen etiketlerini izdüşümlerden uzaklaştır
        fig_force.add_annotation(
            x=t1x / 2,
            y=-0.18,
            text="T₁ₓ",
            showarrow=False,
            font=dict(size=13, color="#444444")
        )
        fig_force.add_annotation(
            x=t2x / 2,
            y=-0.18,
            text="T₂ₓ",
            showarrow=False,
            font=dict(size=13, color="black")
        )

        fig_force.add_annotation(
        x=t1x - 0.35,
        y=t1y / 2 + 0.12,
        text="T₁ᵧ",
        showarrow=False,
        font=dict(size=14, color="#444444")
        )

        fig_force.add_annotation(
            x=t2x + 0.18,
            y=t2y / 2,
            text="T₂ᵧ",
            showarrow=False,
            font=dict(size=13, color="#444444")
        )

        # Ağırlık vektörü
        fig_force.add_annotation(
            x=0,
            y=-1.2,
            ax=0,
            ay=0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.5,
            arrowwidth=3,
            arrowcolor="firebrick"
        )

        # Etiketler
        fig_force.add_annotation(
            x=-0.8 * math.cos(alpha_float),
            y=0.8 * math.sin(alpha_float),
            text=f"T1 = {float(T1):.2f} N",
            showarrow=False,
            font=dict(size=13, color="black")
        )

        fig_force.add_annotation(
            x=0.8 * math.cos(beta_float),
            y=0.8 * math.sin(beta_float),
            text=f"T2 = {float(T2):.2f} N",
            showarrow=False,
            font=dict(size=13, color="black")
        )

        fig_force.add_annotation(
            x=0.25,
            y=-1.2,
            text=f"W = {W:.1f} N",
            showarrow=False
        )
        fig_force.update_layout(
            title=dict(
                text="İki Kablolu Statik Denge",
                x=0.5,
                font=dict(size=21)
            ),
            template="plotly_white",
            height=600,
            showlegend=False,
            margin=dict(l=35, r=35, t=75, b=35),
            plot_bgcolor="white",
            paper_bgcolor="white",
            xaxis=dict(
                visible=False,
                zeroline=False,
                showgrid=False
            ),
            yaxis=dict(
                visible=False,
                zeroline=False,
                showgrid=False,
                scaleanchor="x",
                scaleratio=1
            )
        )

        fig_force.update_yaxes(
            scaleanchor="x",
            scaleratio=1
        )

        st.plotly_chart(
            fig_force,
            use_container_width=True
        )

        st.caption(
            "Kuvvet oklarının uzunlukları şematik olarak "
            "kuvvet büyüklükleriyle orantılıdır."
        )

        st.markdown("### Kuvvet Bileşenlerinin Dengesi")

        st.write("Yatay doğrultuda denge:")
        st.latex(r"T_{1x}+T_{2x}=0")

        st.write("Düşey doğrultuda denge:")
        st.latex(r"T_{1y}+T_{2y}=W")
        st.markdown("### Denge Kontrolü")

        horizontal_balance = -T1 * math.cos(alpha_rad) + T2 * math.cos(beta_rad)

        vertical_balance = (
            T1 * math.sin(alpha_rad)
            + T2 * math.sin(beta_rad)
        )

        st.write(f"Yatay kuvvetler toplamı: {horizontal_balance:.6f} N")
        st.write(f"Düşey kuvvetler toplamı: {vertical_balance:.6f} N")
        st.write(f"Uygulanan ağırlık: {W} N")

        st.write(f"Düşey denge hatası: {abs(vertical_balance - W):.8f} N")
        st.markdown("### Açı Değişiminin Gerilmelere Etkisi")

        angle_change = st.slider(
            "Birinci kablonun açısını değiştir (derece)",
            min_value=-5,
            max_value=5,
            value=1
        )

        new_alpha = math.radians(alpha + angle_change)

        A_new = sp.Matrix([
            [sp.cos(new_alpha), -sp.cos(beta_rad)],
            [sp.sin(new_alpha), sp.sin(beta_rad)]
        ])

        b_new = sp.Matrix([0, W])

        new_solution = A_new.LUsolve(b_new)

        new_T1 = float(new_solution[0])
        new_T2 = float(new_solution[1])

        st.write(f"Yeni T₁: {new_T1:.4f} N")
        st.write(f"Yeni T₂: {new_T2:.4f} N")

        st.write(f"T₁ değişimi: {new_T1 - float(T1):.4f} N")
        st.write(f"T₂ değişimi: {new_T2 - float(T2):.4f} N")

        st.markdown("### Gerilmelerde Yüzde Değişim")

        percent_T1 = abs((new_T1 - float(T1)) / float(T1)) * 100
        percent_T2 = abs((new_T2 - float(T2)) / float(T2)) * 100

        st.metric("T₁ yüzde değişimi", f"%{percent_T1:.4f}")
        st.metric("T₂ yüzde değişimi", f"%{percent_T2:.4f}")


    else:
        st.error("Sistemin tek bir çözümü yok. Gerilme kuvvetleri belirlenemiyor.")

    st.divider()
    st.subheader("Açıya Gore Gerilme Kuvvetlerinin Değişimi")

    st.write(
        "İkinci kablonun açısı ve yük sabit tutulurken, "
        "birinci kablonun açısının gerilmelere etkisi incelenir."
    )

    angles = list(range(1, 90))

    T1_values = []
    T2_values = []

    beta_r = math.radians(beta)

    for angle in angles:

        denominator = math.sin(
            math.radians(angle + beta)
        )

        t1 = W * math.cos(beta_r) / denominator

        t2 = W * math.cos(
            math.radians(angle)
        ) / denominator

        T1_values.append(t1)
        T2_values.append(t2)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=angles,
            y=T1_values,
            mode="lines",
            name="T1"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=angles,
            y=T2_values,
            mode="lines",
            name="T2"
        )
    )

    fig.update_layout(
        xaxis_title="Birinci Kablonun Acisi (Derece)",
        yaxis_title="Gerilme Kuvveti (N)",
        title="Açı-Gerilme Iliskisi"
    )

    st.plotly_chart(fig, use_container_width=True)
    st.divider()
    st.subheader("Determinant Analizi")

    st.write(
        "Bu sistemin determinanti, iki kablonun "
        "açılarınin toplamına bağlıdır."
    )
    st.write("Katsayılar matrisinin determinantı:")

    st.latex(
        r"\det(A)=\cos\alpha\sin\beta"
        r"+\cos\beta\sin\alpha"
    )

    st.write(
        "Trigonometrik toplam özdeşliğinden:"
    )

    st.latex(
        r"\sin(x+y)=\sin x\cos y+\cos x\sin y"
    )

    st.write("Böylece:")

    st.latex(
        r"\det(A)=\sin(\alpha+\beta)"
    )

    st.write(
        "Determinantin mutlak degeri en fazla 1 olabilir. "
        "Bu maksimum deger, açılarin toplami 90 derece "
        "olduğunda elde edilir."
    )
    st.markdown("**Determinantin Fiziksel Yorumu**")

    st.write(
        "Determinant, sistemin katsayilar matrisinin "
        "tersinin olup olmadigini belirler. "
        "Determinant sıfırdan farklı olduğunda gerilme "
        "kuvvetleri tek bir matematiksel cözümle belirlenebilir."
    )

    st.write(
        "Determinantin sıfıra yaklaşması, katsayılar "
        "matrisinin tekil bir matrise yaklaşması anlamına gelir. "
        "Bu durumda sistemin çözümü açı değişimlerine "
        "karşı hassaslaşabilir."
    )

    det_value = float(det_A)

    st.metric(
        "Mevcut Determinant",
        f"{det_value:.4f}"
    )

    if abs(det_value) < 1e-10:

        st.error(
            "Determinant sıfırdır. Sistem tek bir "
            "çözüm belirleyemez."
        )

    else:

        st.success(
            "Determinant sıfırdan farklıdır. "
            "Sistemin tek bir matematiksel çözümü vardır."
        )

    if abs(det_value - 1) < 1e-10:

        st.info(
            "Determinant maksimum değerindedir. "
            "Açılarin toplamı 90 derecedir."
        )
    st.write("Seçili açıdaki değerler:")
    st.write(f"T1 = {float(T1):.2f} N")
    st.write(f"T2 = {float(T2):.2f} N")