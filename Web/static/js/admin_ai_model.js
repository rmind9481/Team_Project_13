window.addEventListener('DOMContentLoaded', drawRpmChart);

function sortByLossRate() {
  const table = document.querySelector('.model-table tbody');
  const rows = Array.from(table.rows);

  rows.sort((a, b) => {
    const aVal = parseFloat(a.cells[4].textContent.trim());
    const bVal = parseFloat(b.cells[4].textContent.trim());
    return aVal - bVal;
  });

  rows.forEach(row => table.appendChild(row));
}

function openApplyModal() {
  document.getElementById('applyModal').style.display = 'flex';
}
function closeApplyModal() {
  document.getElementById('applyModal').style.display = 'none';
}
function confirmApply() {
  closeApplyModal();
  const form = document.querySelector('form');
  const hiddenInput = document.createElement('input');
  hiddenInput.type = 'hidden';
  hiddenInput.name = 'action';
  hiddenInput.value = 'apply';
  form.appendChild(hiddenInput);
  form.submit();
}

function openDeleteModal() {
  document.getElementById('deleteModal').style.display = 'flex';
}
function closeDeleteModal() {
  document.getElementById('deleteModal').style.display = 'none';
}
function confirmDelete() {
  closeDeleteModal();
  const form = document.querySelector('form');
  const selected = form.querySelector('input[name="selected_model"]:checked');
  if (selected) {
    const hiddenInput = document.createElement('input');
    hiddenInput.type = 'hidden';
    hiddenInput.name = 'action';
    hiddenInput.value = `delete:${selected.value}`;
    form.appendChild(hiddenInput);
    form.submit();
  } else {
    alert('삭제할 모델을 선택해주세요.');
  }
}


<script id="enhanced-graph-script">
function toggleModelTable() {
  const graph = document.getElementById('graph-panel');
  const table = document.getElementById('table-panel');
  const buttons = document.getElementById('table-buttons');

  if (graph && table && buttons) {
    const isGraphVisible = graph.style.display !== 'none';
    graph.style.display = isGraphVisible ? 'none' : 'block';
    table.style.display = isGraphVisible ? 'block' : 'none';
    buttons.style.display = isGraphVisible ? 'block' : 'none';
  }
}

function drawRpmChart() {
  fetch('/api/production')
    .then(res => res.json())
    .then(data => {
      const scaleData = data.values;
      const rpmData = data.k_rpm_pv;
      const ctx = document.getElementById('rpmChart').getContext('2d');

      const chart = new Chart(ctx, {
        type: 'line',
        data: {
          labels: [],
          datasets: [
            {
              label: '중량 (scale_pv)',
              data: [],
              borderColor: '#00ffff',
              yAxisID: 'y-left',
              fill: false,
              tension: 0.3
            },
            {
              label: 'RPM (k_rpm_pv)',
              data: [],
              borderColor: '#ff4444',
              yAxisID: 'y-right',
              fill: false,
              tension: 0.3
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: false,
          scales: {
            x: {
              title: { display: true, text: '시간(HH:MM:SS)' },
              ticks: { color: '#ccc' },
              grid: { color: '#333' }
            },
            'y-left': {
              position: 'left',
              title: { display: true, text: '중량 (g)' },
              ticks: { color: '#ccc' },
              grid: { color: '#333' },
              min: 1,
              max: 5
            },
            'y-right': {
              position: 'right',
              title: { display: true, text: 'RPM' },
              ticks: { color: '#ccc' },
              grid: { drawOnChartArea: false },
              min: 140,
              max: 200
            }
          },
          plugins: {
            legend: {
              labels: { color: '#ccc' }
            }
          }
        }
      });

      let index = 0;
      setInterval(() => {
        if (index < scaleData.length) {
          const now = new Date();
          const label = now.toLocaleTimeString('ko-KR', { hour12: false });

          if (chart.data.labels.length >= 10) {
            chart.data.labels.shift();
            chart.data.datasets[0].data.shift();
            chart.data.datasets[1].data.shift();
          }

          chart.data.labels.push(label);
          chart.data.datasets[0].data.push(scaleData[index]);
          chart.data.datasets[1].data.push(rpmData[index]);
          chart.update();

          index++;
        }
      }, 500);
    });
}

window.addEventListener('DOMContentLoaded', drawRpmChart);
