//! Apply the peer restriction before parsing HTTP, including health checks.
use axum::serve::Listener;
use std::{
    ffi::OsStr,
    io,
    net::{IpAddr, SocketAddr},
    os::{
        linux::net::SocketAddrExt,
        unix::{
            ffi::OsStrExt,
            net::{SocketAddr as UnixAddr, UnixDatagram},
        },
    },
};
use tokio::net::{TcpListener, TcpStream};

pub struct Ingress {
    socket: TcpListener,
    peers: Vec<IpAddr>,
}

impl Ingress {
    pub async fn bind(bind: &str, allow: Option<&str>) -> io::Result<Self> {
        let peers = match allow {
            None => vec![],
            Some(list) => list
                .split(',')
                .map(|s| {
                    s.trim().parse::<IpAddr>().map_err(|_| {
                        io::Error::new(io::ErrorKind::InvalidInput, "invalid HAYASE_ALLOWED_IPS")
                    })
                })
                .collect::<io::Result<_>>()?,
        };
        Ok(Self {
            socket: TcpListener::bind(bind).await?,
            peers,
        })
    }
}
impl Listener for Ingress {
    type Io = TcpStream;
    type Addr = SocketAddr;
    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            let (stream, peer) = Listener::accept(&mut self.socket).await;
            if self.peers.is_empty() || self.peers.contains(&peer.ip()) {
                return (stream, peer);
            }
        }
    }
    fn local_addr(&self) -> io::Result<Self::Addr> {
        self.socket.local_addr()
    }
}

pub fn ready(socket: &OsStr) -> io::Result<()> {
    let addr = match socket.as_bytes().strip_prefix(b"@") {
        Some(name) => UnixAddr::from_abstract_name(name)?,
        None => UnixAddr::from_pathname(socket)?,
    };
    UnixDatagram::unbound()?.send_to_addr(b"READY=1", &addr)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[cfg(feature = "server")]
    fn notify_service_manager() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("notify");
        let listener = UnixDatagram::bind(&path).unwrap();
        listener.set_nonblocking(true).unwrap();
        ready(path.as_os_str()).unwrap();
        let mut buf = [0; 32];
        let n = listener.recv(&mut buf).unwrap();
        assert_eq!(&buf[..n], b"READY=1");
    }

    #[tokio::test]
    async fn filter_before_http() {
        use tokio::time::{Duration, timeout};
        assert!(Ingress::bind("127.0.0.1:0", Some("")).await.is_err());
        for (list, ok) in [("127.0.0.2,127.0.0.1", true), ("127.0.0.2", false)] {
            let mut ingress = Ingress::bind("127.0.0.1:0", Some(list)).await.unwrap();
            let _connection = TcpStream::connect(ingress.local_addr().unwrap())
                .await
                .unwrap();
            assert_eq!(
                timeout(Duration::from_millis(100), ingress.accept())
                    .await
                    .is_ok(),
                ok
            );
        }
    }
}
