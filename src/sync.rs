//! The saved loops, the same on every device: phone, Mac and Linux on one Wi-Fi keep
//! each other's bookmarks (src/bookmarks.rs `merge`). Nothing goes through a server.
//!
//! **Pairing**, once: one device shows six digits (`loop pair`), the other is given
//! them (`loop join <code>`). SPAKE2 turns the digits into a key that someone listening
//! can't guess at afterwards, and a wrong code costs one of three tries, so six digits
//! are enough. (A phone can scan them instead: `qr`.) Over that they agree a random key of their own, kept in `sync.json`.
//!
//! **Syncing**: whoever has news (or opens the app, or hasn't for a minute) connects to
//! the other, both send all their loops and deletions, and both merge. The connection
//! is a Noise channel under the pair's key, so only paired devices can read or say
//! anything.
//!
//! **Finding each other**: a UDP broadcast asks who's there; the answer is a random
//! device id and a port, nothing about the person or the loops. The last address is
//! tried first. A device that isn't paired and shows no code opens no sockets at all
//! (macOS would ask about local network access for nothing).

use crate::bookmarks;
use crate::loopdeck::Command;
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Asked over UDP, and served over TCP when it's free (else on any port).
const PORT: u16 = 47_815;
const CODE_FOR: Duration = Duration::from_secs(300);
const TRIES: u32 = 3;
/// Without news, look for the others this often.
const EVERY: Duration = Duration::from_secs(60);
const IO_WAIT: Duration = Duration::from_secs(10);
const NOISE: &str = "Noise_NNpsk0_25519_ChaChaPoly_BLAKE2s";
/// Before the other has shown it has the key, it gets to send this much.
const SMALL: usize = 4096;
/// Everyone's loops, at a few hundred bytes each: far more than anyone saves.
const BIG: usize = 32 << 20;
/// Connections served at once.
const GUESTS: usize = 4;

/// A device paired with.
#[derive(Clone, Serialize, Deserialize)]
struct Peer {
    id: String,
    name: String,
    /// 32 bytes, in hex.
    key: String,
    /// Where it was last.
    #[serde(default)]
    addr: Option<SocketAddr>,
}

/// What the loop panel shows of it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct View {
    /// A line about how it stands.
    pub text: String,
    /// The code to give the other device, while pairing.
    pub code: Option<String>,
    pub paired: bool,
}

struct Code {
    digits: String,
    until: Instant,
    tries: u32,
}

#[derive(Default)]
struct State {
    peers: Vec<Peer>,
    code: Option<Code>,
    /// What's being done or went wrong, until something else happens.
    note: String,
    /// The device last synced with, and when.
    last: Option<(String, Instant)>,
}

/// Where the loops are kept: `bookmarks`, or a test's.
pub trait Store: Send + Sync {
    /// All loops and deletions.
    fn export(&self) -> (Vec<Value>, Vec<(i64, i64)>);
    fn merge(&self, marks: Vec<Value>, gone: &[(i64, i64)]) -> Result<usize>;
    /// Goes up when something changes.
    fn changes(&self) -> u64;
}

struct Saved(String);

impl Store for Saved {
    fn export(&self) -> (Vec<Value>, Vec<(i64, i64)>) {
        (bookmarks::export(&self.0), bookmarks::gone())
    }
    fn merge(&self, marks: Vec<Value>, gone: &[(i64, i64)]) -> Result<usize> {
        bookmarks::merge(marks, gone, &self.0)
    }
    fn changes(&self) -> u64 {
        bookmarks::changes()
    }
}

/// What both send once they're connected.
#[derive(Serialize, Deserialize)]
struct Loops {
    marks: Vec<Value>,
    gone: Vec<(i64, i64)>,
}

/// The first thing said on a connection, in the open.
#[derive(Serialize, Deserialize, PartialEq, Debug)]
#[serde(tag = "stemflow", rename_all = "snake_case")]
enum Hello {
    /// To pair, with the first SPAKE2 message (hex).
    Pair { spake: String },
    /// From a device paired with.
    Sync { from: String },
}

/// The answer to it.
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Answer {
    Go { spake: String },
    No { why: String },
}

/// What a device says of itself while pairing, once the channel is private.
#[derive(Serialize, Deserialize)]
struct Card {
    id: String,
    name: String,
    /// The key from now on (from the one that was given the code).
    #[serde(default)]
    key: String,
}

/// Over UDP.
#[derive(Serialize, Deserialize)]
#[serde(tag = "stemflow", rename_all = "snake_case")]
enum Call {
    Who,
    Here {
        id: String,
        port: u16,
        pairing: bool,
    },
}

/// One device's end of it.
pub struct Node {
    id: String,
    name: String,
    file: Option<PathBuf>,
    store: Box<dyn Store>,
    udp: u16,
    /// Asked instead of the broadcast addresses (tests).
    ask: Option<Vec<SocketAddr>>,
    st: Mutex<State>,
    /// The app is open (on the phone: on screen, or running).
    active: AtomicBool,
    /// Sync now.
    poke: AtomicBool,
    /// One sync at a time from this side.
    busy: Mutex<()>,
    guests: AtomicUsize,
    /// Something the panel shows changed.
    notify: Box<dyn Fn() + Send + Sync>,
}

fn random<const N: usize>() -> Result<[u8; N]> {
    let mut b = [0; N];
    getrandom::fill(&mut b).map_err(|e| anyhow::anyhow!("no randomness: {e}"))?;
    Ok(b)
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Result<Vec<u8>> {
    ensure!(s.len().is_multiple_of(2) && s.is_ascii(), "bad hex");
    (0..s.len() / 2)
        .map(|i| Ok(u8::from_str_radix(&s[2 * i..2 * i + 2], 16)?))
        .collect()
}

fn key(s: &str) -> Result<[u8; 32]> {
    unhex(s)?.try_into().map_err(|_| anyhow::anyhow!("bad key"))
}

fn send(s: &mut TcpStream, b: &[u8]) -> Result<()> {
    s.write_all(&(b.len() as u32).to_be_bytes())?;
    s.write_all(b)?;
    Ok(())
}

fn receive(s: &mut TcpStream, most: usize) -> Result<Vec<u8>> {
    let mut n = [0; 4];
    s.read_exact(&mut n)?;
    let n = u32::from_be_bytes(n) as usize;
    ensure!(n <= most, "too long a message ({n} bytes)");
    let mut b = vec![0; n];
    s.read_exact(&mut b)?;
    Ok(b)
}

/// A private channel under a key both have.
struct Channel {
    s: TcpStream,
    noise: snow::TransportState,
}

impl Channel {
    /// `first`: this side connected. `about`: what was said in the open before, which
    /// both must have heard the same.
    fn open(mut s: TcpStream, key: &[u8; 32], about: &[u8], first: bool) -> Result<Self> {
        let b = snow::Builder::new(NOISE.parse()?)
            .psk(0, key)?
            .prologue(about)?;
        let mut h = if first {
            b.build_initiator()?
        } else {
            b.build_responder()?
        };
        let mut buf = [0; 256];
        for turn in [first, !first] {
            if turn {
                let n = h.write_message(&[], &mut buf)?;
                send(&mut s, &buf[..n])?;
            } else {
                h.read_message(&receive(&mut s, SMALL)?, &mut buf)?;
            }
        }
        Ok(Channel {
            s,
            noise: h.into_transport_mode()?,
        })
    }

    /// In pieces of Noise's most (64 KiB), an empty one last.
    fn send<T: Serialize>(&mut self, v: &T) -> Result<()> {
        let b = serde_json::to_vec(v)?;
        let mut buf = vec![0; 65_535];
        for part in b.chunks(65_000).chain([&[][..]]) {
            let n = self.noise.write_message(part, &mut buf)?;
            send(&mut self.s, &buf[..n])?;
        }
        Ok(())
    }

    fn receive<T: for<'a> Deserialize<'a>>(&mut self) -> Result<T> {
        let mut all = Vec::new();
        let mut buf = vec![0; 65_535];
        loop {
            let m = receive(&mut self.s, 65_535)?;
            let n = self.noise.read_message(&m, &mut buf)?;
            if n == 0 {
                return Ok(serde_json::from_slice(&all)?);
            }
            ensure!(all.len() + n <= BIG, "too much");
            all.extend_from_slice(&buf[..n]);
        }
    }
}

fn spake(code: &str, first: bool) -> (spake2::Spake2<spake2::Ed25519Group>, Vec<u8>) {
    use spake2::{Identity, Password, Spake2};
    let (p, a, b) = (
        Password::new(code.as_bytes()),
        Identity::new(b"stemflow join"),
        Identity::new(b"stemflow pair"),
    );
    if first {
        Spake2::start_a(&p, &a, &b)
    } else {
        Spake2::start_b(&p, &a, &b)
    }
}

fn agreed(s: spake2::Spake2<spake2::Ed25519Group>, theirs: &str) -> Result<[u8; 32]> {
    s.finish(&unhex(theirs)?)
        .map_err(|e| anyhow::anyhow!("pairing: {e}"))?
        .try_into()
        .map_err(|_| anyhow::anyhow!("pairing: bad key"))
}

fn connect(to: SocketAddr) -> Result<TcpStream> {
    let s = TcpStream::connect_timeout(&to, Duration::from_secs(2))?;
    timeouts(&s)?;
    Ok(s)
}

fn timeouts(s: &TcpStream) -> Result<()> {
    s.set_nonblocking(false)?;
    s.set_read_timeout(Some(IO_WAIT))?;
    s.set_write_timeout(Some(IO_WAIT))?;
    let _ = s.set_nodelay(true);
    Ok(())
}

/// The broadcast address of every network this device is on.
fn broadcasts() -> Vec<IpAddr> {
    #[allow(unused_mut)]
    let mut v = vec![IpAddr::V4(Ipv4Addr::BROADCAST)];
    #[cfg(unix)]
    unsafe {
        let mut first: *mut libc::ifaddrs = std::ptr::null_mut();
        if libc::getifaddrs(&mut first) != 0 {
            return v;
        }
        let ip = |a: *const libc::sockaddr| {
            (!a.is_null() && (*a).sa_family as i32 == libc::AF_INET).then(|| {
                let a = std::ptr::read_unaligned(a as *const libc::sockaddr_in);
                u32::from_be(a.sin_addr.s_addr)
            })
        };
        let mut i = first;
        while !i.is_null() {
            let f = (*i).ifa_flags as i32;
            if f & libc::IFF_BROADCAST != 0 && f & libc::IFF_UP != 0 {
                if let (Some(a), Some(m)) = (ip((*i).ifa_addr), ip((*i).ifa_netmask)) {
                    let b = IpAddr::V4(Ipv4Addr::from(a | !m));
                    if m != u32::MAX && !v.contains(&b) {
                        v.push(b);
                    }
                }
            }
            i = (*i).ifa_next;
        }
        libc::freeifaddrs(first);
    }
    v
}

/// What a scanned code says before the digits, so that any other is told apart.
/// (Capitals: a QR code holds them in half the space.)
const SCANNED: &str = "STEMFLOW-PAIR:";

/// The code to scan instead of typing `code`: its rows, top to bottom, a `1` for each
/// dark square, with the white border a scanner needs.
pub fn qr(code: &str) -> Vec<String> {
    const BORDER: i32 = 4;
    let q = qrcodegen::QrCode::encode_text(
        &format!("{SCANNED}{}", digits(code)),
        qrcodegen::QrCodeEcc::Medium,
    )
    .expect("a few letters fit");
    let all = -BORDER..q.size() + BORDER;
    all.clone()
        .map(|y| {
            all.clone()
                .map(|x| if q.get_module(x, y) { '1' } else { '0' })
                .collect()
        })
        .collect()
}

/// "482 913", as typed: with or without the space; or as scanned.
fn digits(code: &str) -> String {
    let code = code.trim();
    code.strip_prefix(SCANNED)
        .unwrap_or(code)
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '-')
        .collect()
}

fn ago(t: Instant) -> String {
    match t.elapsed().as_secs() / 60 {
        0 => "just now".into(),
        m if m < 60 => format!("{m} min ago"),
        m => format!("{} h ago", m / 60),
    }
}

impl Node {
    fn new(
        id: String,
        name: String,
        file: Option<PathBuf>,
        store: Box<dyn Store>,
        notify: Box<dyn Fn() + Send + Sync>,
    ) -> Self {
        let peers = file
            .as_ref()
            .and_then(|f| std::fs::read_to_string(f).ok())
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default();
        Node {
            id,
            name,
            file,
            store,
            udp: PORT,
            ask: None,
            st: Mutex::new(State {
                peers,
                ..Default::default()
            }),
            active: AtomicBool::new(false),
            poke: AtomicBool::new(false),
            busy: Mutex::new(()),
            guests: AtomicUsize::new(0),
            notify,
        }
    }

    fn set_active(&self, on: bool) {
        if !self.active.swap(on, Ordering::Relaxed) && on {
            self.poke.store(true, Ordering::Relaxed);
        }
    }

    fn note(&self, s: impl Into<String>) {
        self.st.lock().unwrap().note = s.into();
        (self.notify)();
    }

    /// Keep who we're paired with, readable only by the person: the keys are in it.
    fn save(&self, st: &State) -> Result<()> {
        let Some(f) = &self.file else { return Ok(()) };
        if let Some(d) = f.parent() {
            std::fs::create_dir_all(d)?;
        }
        let tmp = f.with_extension("json.tmp");
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create(true).truncate(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
        o.open(&tmp)?.write_all(&serde_json::to_vec(&st.peers)?)?;
        std::fs::rename(&tmp, f).context("writing sync.json")
    }

    fn add(&self, card: &Card, key: String, addr: Option<SocketAddr>) -> Result<()> {
        ensure!(
            !card.id.is_empty() && card.id != self.id,
            "that's this device"
        );
        let mut st = self.st.lock().unwrap();
        st.peers.retain(|p| p.id != card.id);
        st.peers.push(Peer {
            id: card.id.clone(),
            name: card.name.chars().take(40).collect(),
            key,
            addr,
        });
        st.code = None;
        st.note = String::new();
        eprintln!("sync: paired with {}", card.name);
        self.save(&st)?;
        drop(st);
        self.poke.store(true, Ordering::Relaxed);
        (self.notify)();
        Ok(())
    }

    pub fn view(&self) -> View {
        let st = self.st.lock().unwrap();
        let code = st
            .code
            .as_ref()
            .filter(|c| c.until > Instant::now())
            .map(|c| format!("{} {}", &c.digits[..3], &c.digits[3..]));
        let names: Vec<&str> = st.peers.iter().map(|p| p.name.as_str()).collect();
        let text = if let Some(c) = &code {
            format!("Scan this or enter {c}")
        } else if !st.note.is_empty() {
            st.note.clone()
        } else if let Some((who, at)) = &st.last {
            format!("Synced with {who} {}", ago(*at))
        } else if !names.is_empty() {
            format!("Paired with {}", names.join(", "))
        } else {
            "Get your loops on your other devices".into()
        };
        View {
            text,
            code,
            paired: !names.is_empty(),
        }
    }

    /// Show a code, or stop showing it.
    fn pair(&self) -> Result<()> {
        let mut st = self.st.lock().unwrap();
        let showing = st.code.take().is_some_and(|c| c.until > Instant::now());
        st.note = String::new();
        if !showing {
            // (the bias of a remainder of 2^64 is nothing)
            let n = u64::from_le_bytes(random()?) % 1_000_000;
            st.code = Some(Code {
                digits: format!("{n:06}"),
                until: Instant::now() + CODE_FOR,
                tries: TRIES,
            });
        }
        drop(st);
        (self.notify)();
        Ok(())
    }

    /// Forget the devices paired with. (They're told when they next ask.)
    fn unpair(&self) -> Result<()> {
        let mut st = self.st.lock().unwrap();
        *st = State::default();
        let r = self.save(&st);
        drop(st);
        (self.notify)();
        r
    }

    /// Whether to be on the network at all.
    fn wanted(&self) -> bool {
        let mut st = self.st.lock().unwrap();
        if st.code.as_ref().is_some_and(|c| c.until <= Instant::now()) {
            st.code = None;
        }
        self.active.load(Ordering::Relaxed) && (st.code.is_some() || !st.peers.is_empty())
    }

    // ------------------------------------------------------------ asking

    /// Who's there: their ids, addresses, and whether they show a code. Stops early
    /// once `enough`.
    fn who(&self, enough: impl Fn(&str, bool) -> bool) -> Result<Vec<(String, SocketAddr, bool)>> {
        let u = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))?;
        u.set_broadcast(true)?;
        u.set_read_timeout(Some(Duration::from_millis(100)))?;
        let to = self.ask.clone().unwrap_or_else(|| {
            broadcasts()
                .into_iter()
                .map(|a| SocketAddr::new(a, self.udp))
                .collect()
        });
        let q = serde_json::to_vec(&Call::Who)?;
        let mut found: Vec<(String, SocketAddr, bool)> = Vec::new();
        let mut buf = [0; 1024];
        // Wi-Fi drops broadcasts now and then: ask a few times
        for _ in 0..4 {
            let sent = to.iter().filter(|a| u.send_to(&q, a).is_ok()).count();
            ensure!(sent > 0, "no network");
            let t = Instant::now();
            while t.elapsed() < Duration::from_millis(500) {
                let Ok((n, from)) = u.recv_from(&mut buf) else {
                    continue;
                };
                let Ok(Call::Here { id, port, pairing }) = serde_json::from_slice(&buf[..n]) else {
                    continue;
                };
                if id == self.id || found.iter().any(|f| f.0 == id) {
                    continue;
                }
                let stop = enough(&id, pairing);
                found.push((id, SocketAddr::new(from.ip(), port), pairing));
                if stop {
                    return Ok(found);
                }
            }
        }
        Ok(found)
    }

    /// Pair with the device showing `code`.
    fn join(&self, code: &str) -> Result<()> {
        let code = digits(code);
        ensure!(
            code.len() == 6 && code.bytes().all(|b| b.is_ascii_digit()),
            "The code is six digits"
        );
        let there = self
            .who(|_, pairing| pairing)
            .context("Couldn't look on the Wi-Fi")?;
        let there: Vec<_> = there.into_iter().filter(|f| f.2).collect();
        ensure!(
            !there.is_empty(),
            "No device showing a code found. Are both on the same Wi-Fi?"
        );
        let mut why = None;
        for (_, addr, _) in there {
            match self.join_at(&code, addr) {
                Ok(()) => return Ok(()),
                Err(e) => why = Some(e),
            }
        }
        Err(why.unwrap())
    }

    fn join_at(&self, code: &str, addr: SocketAddr) -> Result<()> {
        let mut s = connect(addr)?;
        let (sp, mine) = spake(code, true);
        let hello = serde_json::to_vec(&Hello::Pair { spake: hex(&mine) })?;
        send(&mut s, &hello)?;
        let answer = receive(&mut s, SMALL)?;
        let theirs = match serde_json::from_slice(&answer)? {
            Answer::Go { spake } => spake,
            Answer::No { why } => bail!("{why}"),
        };
        let k = agreed(sp, &theirs)?;
        // a wrong code: the other can't read our first message, and hangs up
        let mut c = Channel::open(s, &k, &[hello, answer].concat(), true)
            .map_err(|_| anyhow::anyhow!("That code didn't match"))?;
        let key = hex(&random::<32>()?);
        c.send(&Card {
            id: self.id.clone(),
            name: self.name.clone(),
            key: key.clone(),
        })?;
        let card: Card = c.receive()?;
        self.add(&card, key, Some(addr))
    }

    /// Sync with every device paired with that's there.
    fn sync(&self) {
        let _one = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        let peers = self.st.lock().unwrap().peers.clone();
        for p in peers {
            if let Err(e) = self.sync_with(&p) {
                // not there is as usual as there: say so only when it's told us why
                if let Some(no) = e.downcast_ref::<Refused>() {
                    self.note(format!("{}: {}", p.name, no.0));
                }
            }
        }
    }

    fn sync_with(&self, p: &Peer) -> Result<()> {
        // where it was, else ask around
        if let Some(a) = p.addr {
            // (if not, another device can have that address now: whatever it says)
            if self.sync_at(p, a).is_ok() {
                return Ok(());
            }
        }
        let there = self.who(|id, _| id == p.id)?;
        let (_, addr, _) = there
            .into_iter()
            .find(|f| f.0 == p.id)
            .context("not there")?;
        self.sync_at(p, addr)?;
        let mut st = self.st.lock().unwrap();
        if let Some(q) = st.peers.iter_mut().find(|q| q.id == p.id) {
            q.addr = Some(addr);
        }
        self.save(&st)
    }

    fn sync_at(&self, p: &Peer, addr: SocketAddr) -> Result<()> {
        let mut s = connect(addr)?;
        let hello = serde_json::to_vec(&Hello::Sync {
            from: self.id.clone(),
        })?;
        send(&mut s, &hello)?;
        let answer = receive(&mut s, SMALL)?;
        if let Answer::No { why } = serde_json::from_slice(&answer)? {
            return Err(Refused(why).into());
        }
        let mut c = Channel::open(s, &key(&p.key)?, &[hello, answer].concat(), true)?;
        ensure!(self.knows(p), "unpaired meanwhile");
        c.send(&self.loops())?;
        let l: Loops = c.receive()?;
        self.take(l, p)
    }

    fn loops(&self) -> Loops {
        let (marks, gone) = self.store.export();
        Loops { marks, gone }
    }

    /// Still paired with it (it can be unpaired while a sync is under way).
    fn knows(&self, p: &Peer) -> bool {
        let st = self.st.lock().unwrap();
        st.peers.iter().any(|q| q.id == p.id && q.key == p.key)
    }

    fn take(&self, l: Loops, p: &Peer) -> Result<()> {
        ensure!(self.knows(p), "unpaired meanwhile");
        let from = &p.name;
        let n = self.store.merge(l.marks, &l.gone)?;
        if n > 0 {
            eprintln!("sync: {n} loops changed, from {from}");
        }
        {
            let mut st = self.st.lock().unwrap();
            st.last = Some((from.clone(), Instant::now()));
            st.note = String::new();
        }
        (self.notify)();
        Ok(())
    }

    // ------------------------------------------------------------ answering

    fn serve(&self, mut s: TcpStream) -> Result<()> {
        timeouts(&s)?;
        let hello = receive(&mut s, SMALL)?;
        let no = |s: &mut TcpStream, why: &str| -> Result<()> {
            send(s, &serde_json::to_vec(&Answer::No { why: why.into() })?)
        };
        match serde_json::from_slice(&hello)? {
            Hello::Pair { spake: theirs } => {
                // each go costs a try from the start, however it ends
                let code = {
                    let mut st = self.st.lock().unwrap();
                    let c = st.code.as_mut().filter(|c| c.until > Instant::now());
                    c.filter(|c| c.tries > 0).map(|c| {
                        c.tries -= 1;
                        c.digits.clone()
                    })
                };
                let Some(code) = code else {
                    return no(&mut s, "It isn't showing a code any more");
                };
                let r = self.serve_pair(s, &code, &theirs, &hello);
                if r.is_err() {
                    let mut st = self.st.lock().unwrap();
                    if st.code.as_ref().is_some_and(|c| c.tries == 0) {
                        st.code = None;
                        st.note = "Too many wrong codes: show a new one".into();
                    }
                    drop(st);
                    (self.notify)();
                }
                r
            }
            Hello::Sync { from } => {
                let p = {
                    let st = self.st.lock().unwrap();
                    st.peers.iter().find(|p| p.id == from).cloned()
                };
                let Some(p) = p else {
                    return no(&mut s, "not paired any more, pair again");
                };
                let answer = serde_json::to_vec(&Answer::Go {
                    spake: String::new(),
                })?;
                send(&mut s, &answer)?;
                let mut c = Channel::open(s, &key(&p.key)?, &[hello, answer].concat(), false)?;
                let l: Loops = c.receive()?;
                self.take(l, &p)?;
                c.send(&self.loops())
            }
        }
    }

    fn serve_pair(&self, mut s: TcpStream, code: &str, theirs: &str, hello: &[u8]) -> Result<()> {
        let (sp, mine) = spake(code, false);
        let k = agreed(sp, theirs)?;
        let answer = serde_json::to_vec(&Answer::Go { spake: hex(&mine) })?;
        send(&mut s, &answer)?;
        let mut c = Channel::open(s, &k, &[hello, &answer].concat(), false)?;
        let card: Card = c.receive()?;
        key(&card.key)?;
        // Before it hears so: it syncs at once. (Its address is asked for when it's
        // needed: this one is a passing port.)
        self.add(&card, card.key.clone(), None)?;
        c.send(&Card {
            id: self.id.clone(),
            name: self.name.clone(),
            key: String::new(),
        })
    }

    /// Answer "who's there".
    fn answer(&self, u: &UdpSocket, port: u16) {
        let mut buf = [0; 1024];
        while let Ok((n, from)) = u.recv_from(&mut buf) {
            if !matches!(serde_json::from_slice(&buf[..n]), Ok(Call::Who)) {
                continue;
            }
            let pairing = {
                let st = self.st.lock().unwrap();
                st.code.as_ref().is_some_and(|c| c.until > Instant::now())
            };
            let here = Call::Here {
                id: self.id.clone(),
                port,
                pairing,
            };
            let _ = u.send_to(&serde_json::to_vec(&here).unwrap_or_default(), from);
        }
    }

    /// Run it, on threads of its own, for as long as the app runs.
    fn run(self: &Arc<Self>) {
        let me = self.clone();
        let _ = std::thread::Builder::new()
            .name("sync-serve".into())
            .spawn(move || me.serve_all());
        let me = self.clone();
        let _ = std::thread::Builder::new()
            .name("sync".into())
            .spawn(move || me.watch());
    }

    /// Be there for the others, while wanted.
    fn serve_all(self: &Arc<Self>) {
        let mut open: Option<(TcpListener, Option<UdpSocket>, u16)> = None;
        let mut failed = false;
        loop {
            if !self.wanted() {
                open = None;
                std::thread::sleep(Duration::from_millis(200));
                continue;
            }
            let Some((l, u, port)) = &open else {
                match self.listen() {
                    Ok(x) => {
                        open = Some(x);
                        failed = false;
                    }
                    Err(e) => {
                        if !std::mem::replace(&mut failed, true) {
                            eprintln!("sync: can't listen: {e:#}");
                        }
                        std::thread::sleep(Duration::from_secs(5));
                    }
                }
                continue;
            };
            if let Some(u) = u {
                self.answer(u, *port);
            }
            while let Ok((s, _)) = l.accept() {
                if self.guests.fetch_add(1, Ordering::Relaxed) >= GUESTS {
                    self.guests.fetch_sub(1, Ordering::Relaxed);
                    continue;
                }
                let me = self.clone();
                let r = std::thread::Builder::new()
                    .name("sync-guest".into())
                    .spawn(move || {
                        if let Err(e) = me.serve(s) {
                            eprintln!("sync: a device that connected: {e:#}");
                        }
                        me.guests.fetch_sub(1, Ordering::Relaxed);
                    });
                if r.is_err() {
                    self.guests.fetch_sub(1, Ordering::Relaxed);
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn listen(&self) -> Result<(TcpListener, Option<UdpSocket>, u16)> {
        let any = Ipv4Addr::UNSPECIFIED;
        let l = TcpListener::bind((any, self.udp)).or_else(|_| TcpListener::bind((any, 0)))?;
        l.set_nonblocking(true)?;
        let port = l.local_addr()?.port();
        // Another stemflow here can have it: then only this side can start a sync.
        let u = UdpSocket::bind((any, self.udp)).and_then(|u| {
            u.set_nonblocking(true)?;
            Ok(u)
        });
        if let Err(e) = &u {
            eprintln!("sync: others can't find this device: {e}");
        }
        Ok((l, u.ok(), port))
    }

    /// Start a sync when there's news, when the app opens, and now and then.
    fn watch(&self) {
        let mut seen = self.store.changes();
        let mut last: Option<Instant> = None;
        loop {
            std::thread::sleep(Duration::from_millis(250));
            if !self.wanted() || self.st.lock().unwrap().peers.is_empty() {
                continue;
            }
            let now = self.store.changes();
            let poked = self.poke.swap(false, Ordering::Relaxed);
            if poked || now != seen || last.is_none_or(|t| t.elapsed() >= EVERY) {
                seen = now;
                self.sync();
                last = Some(Instant::now());
            }
        }
    }
}

/// The other device said no, and why.
#[derive(Debug)]
struct Refused(String);

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refused {}

static NODE: OnceLock<Arc<Node>> = OnceLock::new();

/// Start syncing this device's saved loops, as `name` to the others. `notify`: the
/// panel has something new to show.
pub fn start(name: &str, notify: Box<dyn Fn() + Send + Sync>) {
    let id = bookmarks::device_id();
    if id.is_empty() || NODE.get().is_some() {
        return;
    }
    let file = bookmarks::state_dir().map(|d| d.join("sync.json"));
    let store = Box::new(Saved(id.clone()));
    let node = Arc::new(Node::new(id, name.into(), file, store, notify));
    if NODE.set(node.clone()).is_ok() {
        node.run();
    }
}

/// Whether the app is open: only then is it on the network.
pub fn set_active(on: bool) {
    if let Some(n) = NODE.get() {
        n.set_active(on);
    }
}

pub fn view() -> View {
    NODE.get().map_or_else(View::default, |n| n.view())
}

/// This computer's name.
#[allow(dead_code)] // the phone says its own
pub fn host_name() -> String {
    let mut b = [0u8; 256];
    #[cfg(unix)]
    unsafe {
        libc::gethostname(b.as_mut_ptr().cast(), b.len() - 1);
    }
    let n = b.iter().position(|&c| c == 0).unwrap_or(0);
    let s = String::from_utf8_lossy(&b[..n]);
    let s = s.trim_end_matches(".local").trim_end_matches(".lan");
    // (Windows has no gethostname in libc, but tells every program)
    let win = std::env::var("COMPUTERNAME").ok().filter(|_| cfg!(windows));
    if let Some(n) = win.filter(|n| !n.is_empty()) {
        n
    } else if s.is_empty() {
        "computer".into()
    } else {
        s.into()
    }
}

/// Do `c` if it's about loops coming from elsewhere; None if it isn't. It needs no deck.
pub fn command(c: &Command) -> Option<Result<()>> {
    if let Command::Paste(text) = c {
        return Some(crate::share::paste(text).map(|added| {
            if let Some(n) = NODE.get() {
                n.note(added);
            }
        }));
    }
    if !matches!(c, Command::Pair | Command::Join(_) | Command::Unpair) {
        return None;
    }
    let Some(n) = NODE.get() else {
        return Some(Err(anyhow::anyhow!("Syncing isn't running")));
    };
    Some(match c {
        Command::Pair => n.pair(),
        Command::Unpair => n.unpair(),
        Command::Join(code) => {
            // looking takes a second or two: not on the panel's time
            let (n, code) = (n.clone(), code.clone());
            n.note("Looking for the other device…");
            std::thread::spawn(move || {
                if let Err(e) = n.join(&code) {
                    n.note(format!("{e}"));
                }
            });
            Ok(())
        }
        _ => unreachable!(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::BTreeMap;
    use std::sync::atomic::AtomicU64;

    /// Loops as id -> name, merged by who has more (a stand-in for `bookmarks::merge`,
    /// which has its own tests).
    #[derive(Default)]
    struct Fake {
        marks: Mutex<BTreeMap<i64, Value>>,
        gone: Mutex<Vec<(i64, i64)>>,
        n: AtomicU64,
    }

    impl Store for Arc<Fake> {
        fn export(&self) -> (Vec<Value>, Vec<(i64, i64)>) {
            let m = self.marks.lock().unwrap().values().cloned().collect();
            (m, self.gone.lock().unwrap().clone())
        }
        fn merge(&self, marks: Vec<Value>, gone: &[(i64, i64)]) -> Result<usize> {
            let mut m = self.marks.lock().unwrap();
            let mut g = self.gone.lock().unwrap();
            let mut n = 0;
            for v in marks {
                n += m.insert(v["created"].as_i64().unwrap(), v).is_none() as usize;
            }
            for d in gone {
                if !g.contains(d) {
                    g.push(*d);
                }
            }
            for d in g.iter() {
                n += m.remove(&d.0).is_some() as usize;
            }
            if n > 0 {
                self.n.fetch_add(1, Ordering::Relaxed);
            }
            Ok(n)
        }
        fn changes(&self) -> u64 {
            self.n.load(Ordering::Relaxed)
        }
    }

    impl Fake {
        fn save(&self, created: i64) {
            let v = json!({"created": created, "pad": "x".repeat(500)});
            self.marks.lock().unwrap().insert(created, v);
            self.n.fetch_add(1, Ordering::Relaxed);
        }
        fn has(&self) -> Vec<i64> {
            self.marks.lock().unwrap().keys().copied().collect()
        }
    }

    /// Two devices on one machine: each asks at the other's port.
    fn two(dir: &str) -> [(Arc<Node>, Arc<Fake>); 2] {
        let free = || {
            let u = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
            u.local_addr().unwrap().port()
        };
        let ports = [free(), free()];
        let dir = std::env::temp_dir().join(format!("sf-sync-{dir}-{}", std::process::id()));
        [0, 1].map(|i| {
            let f = Arc::new(Fake::default());
            let mut n = Node::new(
                format!("dev{i}"),
                ["Phone", "Mac"][i].into(),
                Some(dir.join(format!("{i}.json"))),
                Box::new(f.clone()),
                Box::new(|| {}),
            );
            n.udp = ports[i];
            n.ask = Some(vec![(Ipv4Addr::LOCALHOST, ports[1 - i]).into()]);
            let n = Arc::new(n);
            n.set_active(true);
            n.run();
            (n, f)
        })
    }

    fn until(what: &str, f: impl Fn() -> bool) {
        let t = Instant::now();
        while !f() {
            assert!(t.elapsed() < Duration::from_secs(20), "waited for {what}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn code(n: &Node) -> String {
        n.view().code.expect("a code")
    }

    #[test]
    fn pairs_and_syncs() {
        let [(phone, pf), (mac, mf)] = two("pair");
        // enough for several of Noise's messages
        (1..=400).for_each(|k| pf.save(k));
        mf.save(1000);
        assert!(!mac.wanted(), "not on the network before it's asked for");
        assert!(phone.join("123456").is_err(), "nobody shows a code");

        mac.pair().unwrap();
        until("the port", || phone.who(|_, p| p).unwrap().len() == 1);
        phone.join(&code(&mac)).unwrap();
        assert!(mac.view().paired && phone.view().paired);
        assert_eq!(mac.view().code, None, "a code is for one device");
        until("each other's loops", || {
            pf.has().len() == 401 && mf.has() == pf.has()
        });
        until("the news", || {
            mac.view().text.starts_with("Synced with Phone")
        });

        // a loop saved, and one deleted: over there by itself
        mf.save(2000);
        until("the new loop", || pf.has().contains(&2000));
        pf.gone.lock().unwrap().push((5, 9));
        pf.merge(vec![], &[]).unwrap();
        until("the deletion", || !mf.has().contains(&5));

        // the pairing is kept
        let again = Node::new(
            "dev1".into(),
            "Mac".into(),
            mac.file.clone(),
            Box::new(mf.clone()),
            Box::new(|| {}),
        );
        assert_eq!(again.view().text, "Paired with Phone");

        // forgotten there: said here, and nothing more is shared
        mac.unpair().unwrap();
        mac.pair().unwrap(); // (still answering)
        until("the port again", || phone.who(|_, p| p).unwrap().len() == 1);
        pf.save(3000);
        until("the refusal", || phone.view().text.contains("pair again"));
        assert!(!mf.has().contains(&3000));
        std::fs::remove_dir_all(mac.file.as_ref().unwrap().parent().unwrap()).unwrap();
    }

    #[test]
    fn wrong_codes_run_out() {
        let [(phone, _), (mac, _)] = two("wrong");
        mac.pair().unwrap();
        until("the port", || phone.who(|_, p| p).unwrap().len() == 1);
        let right = code(&mac);
        let wrong = if right == "000 000" {
            "111111"
        } else {
            "000000"
        };
        for _ in 0..TRIES {
            let e = phone.join(wrong).unwrap_err().to_string();
            assert_eq!(e, "That code didn't match");
        }
        until("the code to go", || mac.view().code.is_none());
        assert!(phone.join(&right).is_err());
        assert!(!mac.view().paired && !phone.view().paired);
        assert!(phone.join("12").is_err());
    }

    /// Someone who isn't paired gets nothing, even knowing a paired device's id.
    #[test]
    fn strangers_get_nothing() {
        let [(phone, pf), (mac, mf)] = two("stranger");
        mf.save(7);
        pf.save(666);
        let card = |id: &str| Card {
            id: id.into(),
            name: id.into(),
            key: String::new(),
        };
        mac.add(&card("dev0"), hex(&[1; 32]), None).unwrap();
        until("the port", || phone.who(|_, _| true).unwrap().len() == 1);
        phone.add(&card("dev1"), hex(&[2; 32]), None).unwrap();
        let p = phone.st.lock().unwrap().peers[0].clone();
        assert!(phone.sync_with(&p).is_err());
        assert_eq!((pf.has(), mf.has()), (vec![666], vec![7]));
    }

    #[test]
    fn small_things() {
        assert_eq!(digits(" 482 913 "), "482913");
        assert_eq!(digits("STEMFLOW-PAIR:482913"), "482913");
        assert_ne!(digits("https://example.com/482913"), "482913");
        assert_eq!(unhex(&hex(&[0, 171, 255])).unwrap(), [0, 171, 255]);
        assert!(unhex("abc").is_err() && unhex("zz").is_err());
        assert!(broadcasts().contains(&IpAddr::V4(Ipv4Addr::BROADCAST)));
    }
}
