//! `G3Client::connect` takes the unit from `TOBII_HOST` instead of
//! scanning. Its own test binary: the environment is process-wide.

mod common;

use tobii::g3_client::HOST_ENV;
use tobii::prelude::*;

use common::mock;

#[tokio::test]
async fn connect_uses_the_host_from_the_environment() {
    let addr = mock::spawn().await;
    std::env::set_var(HOST_ENV, addr.to_string());
    let (mut rx, h) = G3Client::new(G3ClientConfig::default()).connect().await.unwrap();
    assert!(matches!(rx.recv().await, Some(G3Event::Connected(_))));
    assert_eq!(h.address().to_string(), addr.to_string());

    // A bad address is reported as such, not as "no unit found".
    std::env::set_var(HOST_ENV, "127.0.0.1:1");
    let err = G3Client::new(G3ClientConfig::default()).connect().await.err().expect("nothing listens there");
    assert!(format!("{err:#}").contains(HOST_ENV), "{err:#}");
}
