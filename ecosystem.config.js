// PM2 config untuk VPS 1-core (bot saja; training di Kaggle).
// Start:  pm2 start ecosystem.config.js --only bot-crypto
// Logs :  pm2 logs bot-crypto
// Boot :  pm2 save && pm2 startup   (ikuti perintah yang dicetak)
module.exports = {
  apps: [
    {
      name: "bot-crypto",
      cwd: "/home/bot-cryptov2",
      script: "/home/bot-cryptov2/venv/bin/python",
      args: "main.py --mode signal --pairs BTC/USDT ETH/USDT SOL/USDT",
      interpreter: "none",
      autorestart: true,
      watch: false,
      max_memory_restart: "800M",
      restart_delay: 5000,
      kill_timeout: 10000,
      env: {
        PYTHONUNBUFFERED: "1",
        OMP_NUM_THREADS: "1",
        MKL_NUM_THREADS: "1"
      },
      out_file: "./logs/pm2-bot-out.log",
      error_file: "./logs/pm2-bot-error.log",
      merge_logs: true,
      time: true
    }

    // Dashboard dimatikan di VPS 1 core. Jalankan manual kalau perlu:
    // {
    //   name: "bot-dashboard",
    //   cwd: "/home/bot-cryptov2",
    //   script: "/home/bot-cryptov2/venv/bin/python",
    //   args: "-m streamlit run monitoring/dashboard.py --server.port 8501 " +
    //         "--server.address 127.0.0.1 --server.baseUrlPath=/bot-monitor-cryptov2",
    //   interpreter: "none",
    //   autorestart: true,
    //   watch: false,
    //   merge_logs: true,
    //   time: true
    // }
  ]
};
