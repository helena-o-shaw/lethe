cd ~/lethe && /home/lethe/.cargo/bin/cargo build --release && sudo install -m 755 ~/lethe/target/release/lethe /usr/local/bin/
systemctl --user restart lethe.service
lethe check
