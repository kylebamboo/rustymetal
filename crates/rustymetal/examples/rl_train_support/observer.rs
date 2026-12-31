use rustymetal::Result;
use rustymetal::dpo::rl::{RolloutObserver, RolloutObservers};
use rustymetal::serve::chat::ThoughtProtocol;
use rustymetal::serve::loop_guard::ThoughtCycleObserver;
use rustymetal::serve::stream::TokenStreamDecoder;
use rustymetal::tokenizer::Tokenizer;

pub(super) struct Observers<'a> {
    pub tokenizer: &'a Tokenizer,
    pub stop_ids: &'a [u32],
    pub prefilled_open: bool,
}

impl RolloutObservers for Observers<'_> {
    fn start(&self, horizon: usize) -> Box<dyn RolloutObserver + '_> {
        Box::new(Observer {
            factory: self,
            decoder: TokenStreamDecoder::new(
                ThoughtProtocol::XmlThink {
                    prefilled_open: self.prefilled_open,
                },
                true,
                Vec::new(),
            ),
            cycles: ThoughtCycleObserver::new(horizon),
        })
    }
}

struct Observer<'a> {
    factory: &'a Observers<'a>,
    decoder: TokenStreamDecoder,
    cycles: ThoughtCycleObserver,
}

impl RolloutObserver for Observer<'_> {
    fn on_token(&mut self, token: u32) -> Result<bool> {
        let was_thought = self.decoder.is_in_thought_channel();
        self.decoder
            .push_token(self.factory.tokenizer, self.factory.stop_ids, token)?;
        let in_thought = self.decoder.is_in_thought_channel();
        Ok(self
            .cycles
            .on_token(token, was_thought, in_thought)
            .is_some())
    }

    fn thought_tokens(&self) -> usize {
        self.cycles.thought_tokens()
    }
}
