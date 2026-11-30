module.exports = {
  apps: [
    {
      name: "bot-crypto",
      script: "/usr/local/bin/python3.9",
      args: "main.py --mode testnet",
      interpreter: "none", // Memerintahkan PM2 untuk tidak menggunakan node, melainkan mengeksekusi script langsung
      autorestart: true,
      watch: false,
      max_memory_restart: "1G", // Restart otomatis jika RAM melebihi 1GB
      out_file: "./logs/pm2-bot-out.log",
      error_file: "./logs/pm2-bot-error.log",
      merge_logs: true,
      time: true
    },
    {
      name: "bot-dashboard",
      script: "/usr/local/bin/python3.9",
      args: "-m streamlit run monitoring/dashboard.py --server.port 8501 --server.address 127.0.0.1 --server.baseUrlPath=\"/bot-monitor-cryptov2\" --server.enableCORS=false --server.enableXsrfProtection=false",
      interpreter: "none",
      autorestart: true,
      watch: false,
      out_file: "./logs/pm2-dash-out.log",
      error_file: "./logs/pm2-dash-error.log",
      merge_logs: true,
      time: true
    }
  ]
};
